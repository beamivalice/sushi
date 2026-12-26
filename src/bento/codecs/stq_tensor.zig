//! `bento quant` / `dequant` / `verify`: architecture-agnostic STQ quantization, dequantization, and verification
//! for arbitrary `.safetensors` files or sharded directories.
//!
//! Writes self-describing STQ safetensors with `<name>.trellis_pm` (default, 16 KiB page-aligned
//! `pair_major` `[..., OT/2, IT, 2, n]`) or `<name>.trellis` (`pack` `[..., IT, OT, n]`),
//! `<name>.suh` (`F16`), `<name>.svh` (`F16`), and `__metadata__.stq_tensors` carrying original
//! shapes, padding, orientation, codebook, table, window, and rate for lossless round-trip decoding.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("sushi_trellis");
const format = api.format;
const codebook_tables = api.codebook_tables;
const host = @import("tensor_host");
const metal_ctx = @import("../core/metal_ctx.zig");
const io_util = host.io_util;
const encode = @import("encode.zig");
const metal_search = @import("metal_search.zig");
const pack = @import("../core/pack.zig");
const quantize = @import("quantize.zig");
const shard_mod = @import("../core/shard.zig");
const source = @import("../core/source.zig");
const types = @import("types.zig");
const expectError = @import("../core/test_expect.zig").expectError;

pub const stq_version = "1";
const page: usize = shard_mod.page;
const pad_prefix = shard_mod.pad_prefix;
const max_header_bytes: usize = 64 << 20;
const max_dims: usize = 8;

pub const Mode = types.stq_tensor.Mode;
pub const OutDtype = types.stq_tensor.OutDtype;
pub const Rule = types.stq_tensor.Rule;
pub const ResolvedSpec = types.stq_tensor.ResolvedSpec;

pub const Recipe = struct {
    arena: std.heap.ArenaAllocator,
    rules: []const Rule,

    pub fn deinit(self: *Recipe) void {
        self.arena.deinit();
    }
};

pub const Options = types.stq_tensor.Options;
pub const Summary = types.stq_tensor.Summary;
pub const Error = types.stq_tensor.Error;
pub const ReportFn = types.stq_tensor.ReportFn;

pub const parseRateFloat = types.stq_tensor.parseRateFloat;
pub const parseRateText = types.stq_tensor.parseRateText;

/// Accepts bare (`spec1`, `pair1`) and `stq-`-prefixed (`stq-spec1`, `stq-pair1`) codebook names only.
pub fn parseCodebookName(text: []const u8) ?format.Codebook {
    const bare = if (std.mem.startsWith(u8, text, "stq-")) text["stq-".len..] else text;
    const cb = format.Codebook.fromName(bare) orelse return null;
    return switch (cb) {
        .spec1, .pair1 => cb,
        .std1, .mcg, .mul1, .alpha => null,
    };
}

pub const resolveDecodeSpec = types.stq_tensor.resolveDecodeSpec;

/// Parses a CLI `--k-rule` spec: `<glob>=skip` or `<glob>=<K>[:<codebook>[:<table>]]`.
pub fn parseRuleSpec(spec: []const u8) Error!Rule {
    const eq = std.mem.indexOfScalar(u8, spec, '=') orelse return error.BadStqRecipe;
    const pattern = spec[0..eq];
    const rhs = spec[eq + 1 ..];
    if (pattern.len == 0 or rhs.len == 0) return error.BadStqRecipe;
    if (std.mem.eql(u8, rhs, "skip")) {
        return .{ .pattern = pattern, .skip = true };
    }
    var it = std.mem.splitScalar(u8, rhs, ':');
    const k_part = it.next() orelse return error.BadStqRecipe;
    const rate = parseRateText(k_part) orelse return error.BadStqRecipe;
    var cb: ?format.Codebook = null;
    var table_name: []const u8 = "";
    if (it.next()) |cb_part| {
        if (cb_part.len == 0) return error.BadStqRecipe;
        cb = parseCodebookName(cb_part) orelse return error.BadStqRecipe;
        if (it.next()) |tb_part| {
            if (tb_part.len == 0) return error.BadStqRecipe;
            table_name = tb_part;
            if (it.next() != null) return error.BadStqRecipe;
        }
    }
    return .{ .pattern = pattern, .rate = rate, .codebook = cb, .table_name = table_name };
}

/// Parses a JSON mixed-precision recipe file:
/// `{"rules": [{"match": "<glob>", "k": 5, "codebook": "spec1", "codebook_table": "spec1-w16", "window": 16}, {"match": "*router*", "skip": true}]}`.
pub fn parseRecipeJson(allocator: std.mem.Allocator, text: []const u8) !Recipe {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return error.BadStqRecipe;
    if (root != .object) return error.BadStqRecipe;
    const rules_val = root.object.get("rules") orelse return error.BadStqRecipe;
    if (rules_val != .array) return error.BadStqRecipe;
    const out = try a.alloc(Rule, rules_val.array.items.len);
    for (rules_val.array.items, out) |item, *dst| {
        if (item != .object) return error.BadStqRecipe;
        const obj = item.object;
        var kit = obj.iterator();
        while (kit.next()) |kv| {
            const key = kv.key_ptr.*;
            if (!std.mem.eql(u8, key, "match") and
                !std.mem.eql(u8, key, "skip") and
                !std.mem.eql(u8, key, "k") and
                !std.mem.eql(u8, key, "codebook") and
                !std.mem.eql(u8, key, "codebook_table") and
                !std.mem.eql(u8, key, "window"))
            {
                return error.BadStqRecipe;
            }
        }
        const match_val = obj.get("match") orelse return error.BadStqRecipe;
        if (match_val != .string or match_val.string.len == 0) return error.BadStqRecipe;
        var r = Rule{ .pattern = match_val.string };
        if (obj.get("skip")) |sv| {
            if (sv != .bool) return error.BadStqRecipe;
            r.skip = sv.bool;
        }
        if (obj.get("k")) |kv| {
            const k_f64: f64 = switch (kv) {
                .float => |f| f,
                .integer => |iv| @floatFromInt(iv),
                else => return error.BadStqRecipe,
            };
            r.rate = parseRateFloat(k_f64) orelse return error.BadStqRecipe;
        }
        if (obj.get("codebook")) |cv| {
            if (cv != .string) return error.BadStqRecipe;
            r.codebook = parseCodebookName(cv.string) orelse return error.BadStqRecipe;
        }
        if (obj.get("codebook_table")) |tv| {
            if (tv != .string or tv.string.len == 0) return error.BadStqRecipe;
            r.table_name = tv.string;
        }
        if (obj.get("window")) |wv| {
            if (wv == .string and std.mem.eql(u8, wv.string, "16+18")) {
                r.window = .w16_18;
            } else {
                if (wv != .integer or wv.integer < 12 or wv.integer > 18) return error.BadStqRecipe;
                r.window = format.Window.fromBits(wv.integer) orelse return error.BadStqRecipe;
            }
        }
        if (r.skip) {
            if (r.rate != null or r.codebook != null or r.table_name.len > 0 or r.window != null) {
                return error.BadStqRecipe;
            }
        } else if (r.rate == null and r.codebook == null and r.table_name.len == 0 and r.window == null) {
            return error.BadStqRecipe;
        }
        dst.* = r;
    }
    return .{ .arena = arena, .rules = out };
}

/// Resolves a single non-skip rule merged over the default `(base_rate, base_dec)`.
/// When the rule overrides `codebook` without giving `table_name` or `window`, defaults are
/// re-derived for the new codebook instead of carrying an incompatible table from `base_dec`.
pub fn resolveRuleSpec(rule: Rule, base_rate: format.Rate, base_dec: format.Decode) Error!ResolvedSpec {
    const rate = rule.rate orelse base_rate;
    const cb = rule.codebook orelse base_dec.codebook;
    const same_cb = rule.codebook == null or rule.codebook.? == base_dec.codebook;
    const win_opt: ?format.Window = rule.window orelse if (same_cb and (rule.table_name.len == 0 or cb == .pair1)) base_dec.window else null;
    const base_table: []const u8 = if (base_dec.table) |tid|
        (codebook_tables.tableAt(tid, base_dec.codebook) orelse return error.CodebookTableMismatch).name
    else
        "";
    const table_name: []const u8 = if (rule.table_name.len > 0)
        rule.table_name
    else if (same_cb and (rule.window == null or cb == .pair1))
        base_table
    else
        "";
    const dec = try resolveDecodeSpec(rate, cb, table_name, win_opt);
    return .{ .rate = rate, .dec = dec };
}

/// Resolves the effective quantization spec for `name`, returning `null` if a rule skips it.
/// Scans `recipe_rules` then `cli_rules`; last matching rule wins.
pub fn resolveTensorSpec(
    name: []const u8,
    opts: *const Options,
    recipe_rules: []const Rule,
) !?ResolvedSpec {
    var matched: ?Rule = null;
    for (recipe_rules) |r| if (globMatch(r.pattern, name)) {
        matched = r;
    };
    for (opts.rules) |r| if (globMatch(r.pattern, name)) {
        matched = r;
    };
    const m = matched orelse return .{ .rate = opts.rate, .dec = opts.dec };
    if (m.skip) return null;
    return try resolveRuleSpec(m, opts.rate, opts.ruleBase(m));
}

/// Simple glob matcher supporting `*` (any run) and `?` (one byte).
pub fn globMatch(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_p: ?usize = null;
    var star_t: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_p = pi;
            pi += 1;
            star_t = ti;
        } else if (star_p) |sp| {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) / a * a;
}

/// Companion tensors produced by STQ/EXL3 quantization (must never be double-quantized,
/// including 2D `[E, pad_in]` `.suh`/`.svh` scale arrays of 3D quantized tensors).
pub fn isStqCompanionTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".trellis") or
        std.mem.endsWith(u8, name, ".trellis_pm") or
        std.mem.endsWith(u8, name, ".suh") or
        std.mem.endsWith(u8, name, ".svh");
}

fn shouldQuantize(name: []const u8, en: TensorEntry, opts: Options) bool {
    if (std.mem.startsWith(u8, name, pad_prefix)) return false;
    if (isStqCompanionTensor(name)) return false;
    if (en.rank != 2 and en.rank != 3) return false;
    if (!isFloatDtype(en.dtype)) return false;
    var numel: usize = 1;
    for (en.dims()) |d| {
        if (d == 0) return false;
        numel = std.math.mul(usize, numel, d) catch return false;
    }
    if (numel < opts.min_numel) return false;
    if (opts.include.len != 0) {
        var matched = false;
        for (opts.include) |pat| if (globMatch(pat, name)) {
            matched = true;
            break;
        };
        if (!matched) return false;
    }
    for (opts.exclude) |pat| if (globMatch(pat, name)) return false;
    return true;
}

fn isFloatDtype(dt: []const u8) bool {
    return std.mem.eql(u8, dt, "F32") or std.mem.eql(u8, dt, "F16") or std.mem.eql(u8, dt, "BF16");
}

const TensorEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [max_dims]usize = @splat(0),
    rank: usize = 0,
    start: u64 = 0,
    end: u64 = 0,

    fn dims(self: *const TensorEntry) []const usize {
        return self.shape[0..self.rank];
    }

    fn lessThan(_: void, a: TensorEntry, b: TensorEntry) bool {
        return a.start < b.start;
    }

    fn parse(name: []const u8, v: std.json.Value) !TensorEntry {
        if (v != .object) return error.BadSafetensorsHeader;
        const dt = v.object.get("dtype") orelse return error.BadSafetensorsHeader;
        const sh = v.object.get("shape") orelse return error.BadSafetensorsHeader;
        const offs = v.object.get("data_offsets") orelse return error.BadSafetensorsHeader;
        if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2 or sh.array.items.len > max_dims) {
            return error.BadSafetensorsHeader;
        }
        const lo = offs.array.items[0];
        const hi = offs.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) {
            return error.BadSafetensorsHeader;
        }
        var en = TensorEntry{
            .name = name,
            .dtype = dt.string,
            .rank = sh.array.items.len,
            .start = @intCast(lo.integer),
            .end = @intCast(hi.integer),
        };
        for (sh.array.items, 0..) |d, i| {
            if (d != .integer or d.integer < 0) return error.BadSafetensorsHeader;
            en.shape[i] = @intCast(d.integer);
        }
        return en;
    }
};

const OpenedFile = struct {
    allocator: std.mem.Allocator,
    fd: std.c.fd_t,
    header_len: u64,
    header_bytes: []u8,
    parsed: std.json.Parsed(std.json.Value),
    root: std.json.ObjectMap,

    fn open(allocator: std.mem.Allocator, path: []const u8) !OpenedFile {
        const zpath = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(zpath);
        const fd = std.c.open(zpath.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SourceOpenFailed;
        errdefer _ = std.c.close(fd);
        var len_buf: [8]u8 = undefined;
        try source.preadAll(fd, &len_buf, 0);
        const hlen = std.mem.readInt(u64, &len_buf, .little);
        if (hlen == 0 or hlen > max_header_bytes) return error.BadSafetensorsHeader;
        const hbytes = try allocator.alloc(u8, @intCast(hlen));
        errdefer allocator.free(hbytes);
        try source.preadAll(fd, hbytes, 8);
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, hbytes, .{}) catch return error.BadSafetensorsHeader;
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.BadSafetensorsHeader;
        return .{
            .allocator = allocator,
            .fd = fd,
            .header_len = hlen,
            .header_bytes = hbytes,
            .parsed = parsed,
            .root = parsed.value.object,
        };
    }

    fn close(self: *OpenedFile) void {
        _ = std.c.close(self.fd);
        self.parsed.deinit();
        self.allocator.free(self.header_bytes);
    }

    fn readBytes(self: *const OpenedFile, allocator: std.mem.Allocator, en: TensorEntry) ![]align(8) u8 {
        const len: usize = @intCast(en.end - en.start);
        const buf = try allocator.alignedAlloc(u8, .of(u64), len);
        errdefer allocator.free(buf);
        if (len > 0) try source.preadAll(self.fd, buf, 8 + self.header_len + en.start);
        return buf;
    }

    fn readBytesReported(
        self: *const OpenedFile,
        allocator: std.mem.Allocator,
        en: TensorEntry,
        report: ?ReportFn,
        report_ctx: ?*anyopaque,
    ) ![]align(8) u8 {
        return self.readBytes(allocator, en) catch |err| {
            if (report) |rep| {
                var line_buf: [512]u8 = undefined;
                const line = std.fmt.bufPrint(&line_buf, "{s}: read failed ({d} bytes): {s}", .{
                    en.name, en.end - en.start, @errorName(err),
                }) catch "";
                if (line.len > 0) rep(report_ctx, line);
            }
            return err;
        };
    }

    fn readSliceBytes(self: *const OpenedFile, allocator: std.mem.Allocator, en: TensorEntry, rel_offset: u64, len: usize) ![]align(8) u8 {
        const total = en.end - en.start;
        const end = std.math.add(u64, rel_offset, len) catch return error.ShapeMismatch;
        if (end > total) return error.ShapeMismatch;
        const buf = try allocator.alignedAlloc(u8, .of(u64), len);
        errdefer allocator.free(buf);
        if (len > 0) try source.preadAll(self.fd, buf, 8 + self.header_len + en.start + rel_offset);
        return buf;
    }

    fn metadataString(self: *const OpenedFile, key: []const u8) ?[]const u8 {
        const m = self.root.get("__metadata__") orelse return null;
        if (m != .object) return null;
        const v = m.object.get(key) orelse return null;
        return if (v == .string) v.string else null;
    }

    fn collectEntries(self: *const OpenedFile, allocator: std.mem.Allocator) ![]TensorEntry {
        var list = std.ArrayList(TensorEntry).empty;
        errdefer list.deinit(allocator);
        var it = self.root.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            try list.append(allocator, try TensorEntry.parse(kv.key_ptr.*, kv.value_ptr.*));
        }
        std.mem.sortUnstable(TensorEntry, list.items, {}, TensorEntry.lessThan);
        return list.toOwnedSlice(allocator);
    }
};

const ShardStamp = struct {
    codebook: ?[]const u8 = null,
    window: ?[]const u8 = null,
    table: ?[]const u8 = null,
    digest: ?[]const u8 = null,

    fn from(file: *const OpenedFile) ShardStamp {
        return .{
            .codebook = file.metadataString("codebook"),
            .window = file.metadataString("window"),
            .table = file.metadataString("codebook_table"),
            .digest = file.metadataString("codebook_digest"),
        };
    }
};

const StqTensorMeta = struct {
    orig_shape: [3]usize = @splat(0),
    orig_rank: usize = 2,
    padded_in: usize = 0,
    padded_out: usize = 0,
    n: u32 = 0,
    codebook: format.Codebook = .spec1,
    table_name: []const u8 = "",
    digest: ?[]const u8 = null,
    window: format.Window = .w16,
    tile_order: format.TileOrder = .pair_major,
    transposed: bool = true,

    fn decodeSpec(self: *const StqTensorMeta, shard: ShardStamp) !format.Decode {
        if (self.codebook != .spec1 and self.codebook != .pair1) return error.CodebookUnsupported;
        if (self.codebook == .pair1 and self.window != .w16 and self.window != .w18) return error.Pair1WindowNot16;
        const rate: format.Rate = .{ .n = self.n };
        const tid: ?u8 = if (self.table_name.len > 0) blk: {
            const tb = codebook_tables.lookup(self.table_name) orelse return error.TrellisCodebookTableUnknown;
            if (tb.codebook != self.codebook) return error.TrellisCodebookTableCodebookMismatch;
            if (!tb.admits(self.window)) return error.TrellisCodebookTableWindowMismatch;
            if (tb.row(rate) == null) return error.TrellisCodebookTableRateMissing;
            break :blk codebook_tables.index(tb);
        } else null;
        const dec: format.Decode = .{ .codebook = self.codebook, .window = self.window, .table = tid };
        switch (self.codebook) {
            .spec1 => {
                if (tid == null) return error.TrellisCodebookTableUnknown;
                if (dec.hashMask(rate) == null) return error.TrellisCodebookTableRateMissing;
            },
            .pair1 => {
                if (dec.pairForRate(rate) == null) return error.TrellisCodebookTableRateMissing;
            },
            .std1, .mcg, .mul1, .alpha => unreachable,
        }
        if (dec.isPair1V2() or dec.isPair1W18V3()) {
            const table = codebook_tables.tables[dec.table.?];
            if (shard.codebook) |cb| if (!std.mem.eql(u8, cb, "pair1") and !std.mem.eql(u8, cb, "mixed")) return error.CodebookTableMismatch;
            if (shard.window) |win| {
                const mixed = std.mem.eql(u8, win, "16+18");
                if (mixed and (!table.admits(.w16_18) or self.window != format.Window.w16_18.effectiveForRate(rate))) return error.TrellisCodebookTableWindowMismatch;
                if (!mixed and !std.mem.eql(u8, win, self.window.text())) return error.TrellisCodebookTableWindowMismatch;
            }
            if (shard.table) |name| if (!std.mem.eql(u8, name, table.name)) return error.CodebookTableMismatch;
            if (shard.digest) |d| if (!std.mem.eql(u8, d, table.digest)) return error.TrellisCodebookTableDigestMismatch;
            if (self.digest) |d| if (!std.mem.eql(u8, d, table.digest)) return error.TrellisCodebookTableDigestMismatch;
            if (self.digest == null and shard.digest == null) return error.TrellisCodebookTableDigestMismatch;
        } else {
            for ([_][]const u8{ "pair1-v2", "pair1-w18-v3" }) |name| {
                const digest = codebook_tables.lookup(name).?.digest;
                if (std.mem.eql(u8, shard.table orelse "", name) or std.mem.eql(u8, shard.digest orelse "", digest) or std.mem.eql(u8, self.digest orelse "", digest)) return error.CodebookTableMismatch;
            }
        }
        return dec;
    }

    fn parse(v: std.json.Value) !StqTensorMeta {
        if (v != .object) return error.BadStqMetadata;
        const obj = v.object;
        const sh = obj.get("orig_shape") orelse return error.BadStqMetadata;
        const pin = obj.get("padded_in") orelse return error.BadStqMetadata;
        const pout = obj.get("padded_out") orelse return error.BadStqMetadata;
        const nv = obj.get("n") orelse return error.BadStqMetadata;
        const cbv = obj.get("codebook") orelse return error.BadStqMetadata;
        const wv = obj.get("window") orelse return error.BadStqMetadata;
        const tov = obj.get("tile_order") orelse return error.BadStqMetadata;
        const trv = obj.get("transposed") orelse return error.BadStqMetadata;
        if (sh != .array or (sh.array.items.len != 2 and sh.array.items.len != 3)) return error.BadStqMetadata;
        if (pin != .integer or pout != .integer or nv != .integer or wv != .integer) return error.BadStqMetadata;
        if (cbv != .string or tov != .string or trv != .bool) return error.BadStqMetadata;
        const padded_in = std.math.cast(usize, pin.integer) orelse return error.BadStqMetadata;
        const padded_out = std.math.cast(usize, pout.integer) orelse return error.BadStqMetadata;
        const n = std.math.cast(u32, nv.integer) orelse return error.BadStqMetadata;
        if (padded_in == 0 or padded_out == 0) return error.BadStqMetadata;
        if (n % 2 != 0 or n < format.Rate.min_n or n > format.Rate.max_n) return error.BadStqMetadata;
        const cb = format.Codebook.fromName(cbv.string) orelse return error.BadStqMetadata;
        const win = format.Window.fromBits(wv.integer) orelse return error.BadStqMetadata;
        const to: format.TileOrder = if (std.mem.eql(u8, tov.string, "pair_major"))
            .pair_major
        else if (std.mem.eql(u8, tov.string, "pack"))
            .pack
        else
            return error.BadStqMetadata;
        var table_name: []const u8 = "";
        if (obj.get("table")) |tv| {
            if (tv != .string) return error.BadStqMetadata;
            table_name = tv.string;
        }
        const digest = if (obj.get("codebook_digest")) |dv| blk: {
            if (dv != .string) return error.BadStqMetadata;
            break :blk dv.string;
        } else null;
        var m = StqTensorMeta{
            .orig_rank = sh.array.items.len,
            .padded_in = padded_in,
            .padded_out = padded_out,
            .n = n,
            .codebook = cb,
            .table_name = table_name,
            .digest = digest,
            .window = win,
            .tile_order = to,
            .transposed = trv.bool,
        };
        for (sh.array.items, 0..) |d, i| {
            if (d != .integer or d.integer <= 0) return error.BadStqMetadata;
            m.orig_shape[i] = std.math.cast(usize, d.integer) orelse return error.BadStqMetadata;
        }
        const is3d = m.orig_rank == 3;
        const d0 = if (is3d) m.orig_shape[1] else m.orig_shape[0];
        const d1 = if (is3d) m.orig_shape[2] else m.orig_shape[1];
        const orig_out = if (m.transposed) d0 else d1;
        const orig_in = if (m.transposed) d1 else d0;
        if (m.padded_in % format.HAD_DIM != 0 or m.padded_out % format.HAD_DIM != 0) return error.BadStqMetadata;
        if (orig_in > m.padded_in or orig_out > m.padded_out) return error.BadStqMetadata;
        return m;
    }
};

/// Safetensors writer supporting 16 KiB page alignment for `trellis_pm` tensors (matching `shard.zig`).
const StqShardWriter = struct {
    allocator: std.mem.Allocator,
    stem: []const u8,
    pair_major: bool,
    header: std.ArrayList(u8) = .empty,
    payload: std.ArrayList(u8) = .empty,
    pads: usize = 0,
    count: usize = 0,

    fn init(allocator: std.mem.Allocator, file_name: []const u8, pair_major: bool) StqShardWriter {
        const stem = if (std.mem.endsWith(u8, file_name, ".safetensors"))
            file_name[0 .. file_name.len - ".safetensors".len]
        else
            file_name;
        return .{ .allocator = allocator, .stem = stem, .pair_major = pair_major };
    }

    fn deinit(self: *StqShardWriter) void {
        self.header.deinit(self.allocator);
        self.payload.deinit(self.allocator);
    }

    fn add(self: *StqShardWriter, name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8, page_align: bool) !void {
        if (page_align) {
            if (self.payload.items.len % page != 0) {
                const gap = page - self.payload.items.len % page;
                const start_pad = self.payload.items.len;
                const pad_key = try std.fmt.allocPrint(self.allocator, "{s}{s}.{d}", .{ pad_prefix, self.stem, self.pads });
                defer self.allocator.free(pad_key);
                try self.header.print(self.allocator, ",{f}:{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ std.json.fmt(pad_key, .{}), gap, start_pad, start_pad + gap });
                try self.payload.appendNTimes(self.allocator, 0, gap);
                self.pads += 1;
            }
        }
        const start = self.payload.items.len;
        try self.payload.appendSlice(self.allocator, bytes);
        try self.header.print(self.allocator, ",{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(name, .{}), dtype });
        for (shape, 0..) |d, i| try self.header.print(self.allocator, "{s}{d}", .{ if (i == 0) "" else ",", d });
        try self.header.print(self.allocator, "],\"data_offsets\":[{d},{d}]}}", .{ start, start + bytes.len });
        self.count += 1;
    }

    fn flush(self: *StqShardWriter, io: std.Io, dir: std.Io.Dir, file_name: []const u8, metadata: []const [2][]const u8) !void {
        var head = std.ArrayList(u8).empty;
        defer head.deinit(self.allocator);
        try head.appendSlice(self.allocator, "{\"__metadata__\":{");
        for (metadata, 0..) |pair, i| {
            try head.print(self.allocator, "{s}{f}:{f}", .{ if (i == 0) "" else ",", std.json.fmt(pair[0], .{}), std.json.fmt(pair[1], .{}) });
        }
        try head.append(self.allocator, '}');
        try head.appendSlice(self.allocator, self.header.items);
        try head.append(self.allocator, '}');
        const align_to: usize = if (self.pair_major) page else 8;
        while ((8 + head.items.len) % align_to != 0) try head.append(self.allocator, ' ');

        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, head.items.len, .little);

        const tmp_name = try std.fmt.allocPrint(self.allocator, ".{s}.tmp", .{file_name});
        defer self.allocator.free(tmp_name);
        var file = try dir.createFile(io, tmp_name, .{});
        // Armed before any write so a failed write/sync never leaves a partial `.tmp` behind.
        errdefer dir.deleteFile(io, tmp_name) catch {};
        {
            defer file.close(io);
            try file.writeStreamingAll(io, &len_buf);
            try file.writeStreamingAll(io, head.items);
            try pack.writeAllChunked(file, io, self.payload.items);
            try shard_mod.fullSync(file.handle);
        }
        try dir.rename(tmp_name, dir, file_name, io);
        try shard_mod.fullSyncDir(dir);
    }
};

fn decodeFloatToF32(dtype: []const u8, raw: []align(8) const u8, dst: []f32) !void {
    if (std.mem.eql(u8, dtype, "F32")) {
        if (raw.len % @sizeOf(f32) != 0) return error.ShapeMismatch;
        const src: []const f32 = std.mem.bytesAsSlice(f32, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        @memcpy(dst, src);
    } else if (std.mem.eql(u8, dtype, "BF16")) {
        if (raw.len % @sizeOf(u16) != 0) return error.ShapeMismatch;
        const src: []const u16 = std.mem.bytesAsSlice(u16, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        try source.decodeBf16ToF32(src, dst);
    } else if (std.mem.eql(u8, dtype, "F16")) {
        if (raw.len % @sizeOf(u16) != 0) return error.ShapeMismatch;
        const src: []const u16 = std.mem.bytesAsSlice(u16, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        format.f16BitsSliceToF32(src, dst);
    } else if (std.mem.eql(u8, dtype, "F64")) {
        if (raw.len % @sizeOf(f64) != 0) return error.ShapeMismatch;
        const src: []const f64 = std.mem.bytesAsSlice(f64, raw);
        if (src.len != dst.len) return error.ShapeMismatch;
        var i: usize = 0;
        while (i + 8 <= src.len) : (i += 8) {
            const v: @Vector(8, f64) = src[i..][0..8].*;
            dst[i..][0..8].* = @as(@Vector(8, f32), @floatCast(v));
        }
        while (i < src.len) : (i += 1) dst[i] = @floatCast(src[i]);
    } else {
        return error.UnsupportedDtype;
    }
}

fn encodeF32ToDtype(allocator: std.mem.Allocator, dtype: OutDtype, src: []const f32) ![]u8 {
    switch (dtype) {
        .f32 => {
            const out = try allocator.alloc(u8, src.len * 4);
            @memcpy(out, std.mem.sliceAsBytes(src));
            return out;
        },
        .bf16 => {
            const out = try allocator.alloc(u8, src.len * 2);
            // Convert in stack chunks straight into the LE output: no second full-size buffer.
            var chunk: [1024]u16 = undefined;
            var i: usize = 0;
            while (i < src.len) {
                const n: usize = @min(chunk.len, src.len - i);
                pack.bf16FromF32Slice(src[i..][0..n], chunk[0..n]);
                if (comptime builtin.cpu.arch.endian() == .little) {
                    @memcpy(out[i * 2 ..][0 .. n * 2], std.mem.sliceAsBytes(chunk[0..n]));
                } else {
                    for (chunk[0..n], 0..) |h, k| std.mem.writeInt(u16, out[(i + k) * 2 ..][0..2], h, .little);
                }
                i += n;
            }
            return out;
        },
        .f16 => {
            const out = try allocator.alloc(u8, src.len * 2);
            var chunk: [1024]u16 = undefined;
            var i: usize = 0;
            while (i < src.len) {
                const n: usize = @min(chunk.len, src.len - i);
                format.f32SliceToF16Bits(src[i..][0..n], chunk[0..n]);
                if (comptime builtin.cpu.arch.endian() == .little) {
                    @memcpy(out[i * 2 ..][0 .. n * 2], std.mem.sliceAsBytes(chunk[0..n]));
                } else {
                    for (chunk[0..n], 0..) |h, k| std.mem.writeInt(u16, out[(i + k) * 2 ..][0..2], h, .little);
                }
                i += n;
            }
            return out;
        },
    }
}

fn outDtypeTag(dt: OutDtype) []const u8 {
    return switch (dt) {
        .bf16 => "BF16",
        .f16 => "F16",
        .f32 => "F32",
    };
}

/// Cache-blocked 4x4 SIMD transpose: `dst[c * dst_stride + r] = src[r * src_stride + c]`
/// for `r in 0..rows`, `c in 0..cols`.
fn transposeF32Blocked(
    dst: []f32,
    dst_stride: usize,
    src: []const f32,
    src_stride: usize,
    rows: usize,
    cols: usize,
) void {
    const tile: usize = 32;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += tile) {
        const r_end = @min(r0 + tile, rows);
        var c0: usize = 0;
        while (c0 < cols) : (c0 += tile) {
            const c_end = @min(c0 + tile, cols);
            var r = r0;
            while (r + 4 <= r_end) : (r += 4) {
                var c = c0;
                while (c + 4 <= c_end) : (c += 4) {
                    const tr = source.transpose4x4F32(
                        src[(r + 0) * src_stride + c ..][0..4].*,
                        src[(r + 1) * src_stride + c ..][0..4].*,
                        src[(r + 2) * src_stride + c ..][0..4].*,
                        src[(r + 3) * src_stride + c ..][0..4].*,
                    );
                    dst[(c + 0) * dst_stride + r ..][0..4].* = tr[0];
                    dst[(c + 1) * dst_stride + r ..][0..4].* = tr[1];
                    dst[(c + 2) * dst_stride + r ..][0..4].* = tr[2];
                    dst[(c + 3) * dst_stride + r ..][0..4].* = tr[3];
                }
                while (c < c_end) : (c += 1) {
                    inline for (0..4) |dr| dst[c * dst_stride + (r + dr)] = src[(r + dr) * src_stride + c];
                }
            }
            while (r < r_end) : (r += 1) {
                for (c0..c_end) |c| dst[c * dst_stride + r] = src[r * src_stride + c];
            }
        }
    }
}

/// Loads one 2D slice of `src` (`d0 x d1`) into zero-padded `[pad_in, pad_out]` f32 buffer.
/// When `transpose` is true, `src` is `[orig_out, orig_in]`; otherwise `[orig_in, orig_out]`.
fn loadPaddedMatrix(dst: []f32, src: []const f32, orig_in: usize, orig_out: usize, pad_in: usize, pad_out: usize, transpose: bool) void {
    _ = pad_in;
    @memset(dst, 0);
    if (transpose) {
        transposeF32Blocked(dst, pad_out, src, orig_in, orig_out, orig_in);
    } else {
        for (0..orig_in) |i| {
            @memcpy(dst[i * pad_out ..][0..orig_out], src[i * orig_out ..][0..orig_out]);
        }
    }
}

/// Unpads `[pad_in, pad_out]` f32 matrix back to `orig_shape` (`[orig_out, orig_in]` if `transpose`, else `[orig_in, orig_out]`).
fn unpadMatrix(dst: []f32, src: []const f32, orig_in: usize, orig_out: usize, pad_in: usize, pad_out: usize, transpose: bool) void {
    _ = pad_in;
    if (transpose) {
        transposeF32Blocked(dst, orig_in, src, pad_out, orig_in, orig_out);
    } else {
        for (0..orig_in) |i| {
            @memcpy(dst[i * orig_out ..][0..orig_out], src[i * pad_out ..][0..orig_out]);
        }
    }
}

/// Fast data-free (`H = I`) GPU STQ quantization of a padded `[pad_in, pad_out]` matrix.
/// Skips `in x in` Hessian allocation and Cholesky since `H = I` has no input cross-correlation.
pub fn quantizeMatrixIdentity(
    allocator: std.mem.Allocator,
    w_pad: []const f32,
    pad_in: usize,
    pad_out: usize,
    seed: u64,
    name: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
) !quantize.Quantized {
    const both = try quantize.signs(allocator, seed, name, pad_in + pad_out);
    defer allocator.free(both);
    var reg = try quantize.regularize(allocator, w_pad, pad_in, pad_out, both[0..pad_in], both[pad_in..], .auto, null);
    defer reg.deinit(allocator);

    var gs: [1]f32 = undefined;
    const inners = [_][]const f32{reg.inner};
    try metal_search.globalScaleBatch(allocator, null, rate, dec, pin_pass, &inners, pad_in, pad_out, &gs);
    const g = gs[0];
    {
        const gv: @Vector(8, f32) = @splat(g);
        var idx: usize = 0;
        while (idx + 8 <= reg.inner.len) : (idx += 8) {
            reg.inner[idx..][0..8].* = @as(@Vector(8, f32), reg.inner[idx..][0..8].*) * gv;
        }
        while (idx < reg.inner.len) : (idx += 1) reg.inner[idx] *= g;
    }

    const it = pad_in / 16;
    const ot = pad_out / 16;
    const n_tiles = it * ot;
    const tiles = try allocator.alloc(f32, n_tiles * encode.tile_len);
    defer allocator.free(tiles);
    for (0..it) |tk| for (0..ot) |tn| {
        const dst = tiles[(tk * ot + tn) * encode.tile_len ..][0..encode.tile_len];
        for (0..16) |r| {
            @memcpy(dst[r * 16 ..][0..16], reg.inner[(tk * 16 + r) * pad_out + tn * 16 ..][0..16]);
        }
    };

    const do_refit = quantize.svhRefitEnabled();
    const recon_tiles: ?[]f32 = if (do_refit) try allocator.alloc(f32, n_tiles * encode.tile_len) else null;
    defer if (recon_tiles) |rt| allocator.free(rt);
    const packed_out = try allocator.alloc(u16, n_tiles * rate.n);
    errdefer allocator.free(packed_out);
    try metal_search.encodeTiles(allocator, rate, dec, tiles, packed_out, recon_tiles, pin_pass);

    const suh = try allocator.alloc(u16, pad_in);
    errdefer allocator.free(suh);
    for (suh, reg.suh) |*o, v| o.* = format.f32ToF16Bits(v / g);

    const svh = try allocator.alloc(u16, pad_out);
    errdefer allocator.free(svh);
    format.f32SliceToF16Bits(reg.svh, svh);

    if (recon_tiles) |rt| {
        const rec = try allocator.alloc(f32, pad_in * pad_out);
        defer allocator.free(rec);
        for (0..it) |tk| for (0..ot) |tn| {
            const src = rt[(tk * ot + tn) * encode.tile_len ..][0..encode.tile_len];
            for (0..16) |r| {
                @memcpy(rec[(tk * 16 + r) * pad_out + tn * 16 ..][0..16], src[r * 16 ..][0..16]);
            }
        };
        const q_base = try allocator.alloc(f32, pad_in * pad_out);
        defer allocator.free(q_base);
        try quantize.reconstructQBaseInto(q_base, rec, suh, pad_in, pad_out);
        _ = try quantize.refitSvhIdentity(w_pad, q_base, pad_in, pad_out, svh);
    }

    return .{ .packed_out = packed_out, .suh = suh, .svh = svh, .g = g };
}

/// Calibrated GPU STQ quantization of a padded `[pad_in, pad_out]` matrix with Hessian `[pad_in, pad_in]`.
pub fn quantizeMatrixWithHessian(
    allocator: std.mem.Allocator,
    w_pad: []const f32,
    h_pad: []const f32,
    pad_in: usize,
    pad_out: usize,
    seed: u64,
    name: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
) !quantize.Quantized {
    const both = try quantize.signs(allocator, seed, name, pad_in + pad_out);
    defer allocator.free(both);
    const jobs = [_]metal_search.TensorJob{.{
        .w = w_pad,
        .h = h_pad,
        .sign_in = both[0..pad_in],
        .sign_out = both[pad_in..],
    }};
    var prepared = try metal_search.prepareBatch(allocator, null, &jobs, pad_in, pad_out, .auto, .f64);
    defer prepared.deinit();
    var res: [1]quantize.Quantized = undefined;
    metal_search.finishBatch(allocator, null, &prepared, rate, dec, pin_pass, null, &res, null) catch |e| return @errorCast(e);
    return res[0];
}

fn floatDtypeElemSize(dtype: []const u8) !usize {
    if (std.mem.eql(u8, dtype, "F32")) return 4;
    if (std.mem.eql(u8, dtype, "F64")) return 8;
    if (std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "BF16")) return 2;
    return error.UnsupportedDtype;
}

fn findHessianEntry(hf: *const OpenedFile, tensor_name: []const u8) !?TensorEntry {
    if (hf.root.getEntry(tensor_name)) |e| return try TensorEntry.parse(e.key_ptr.*, e.value_ptr.*);
    var buf: [512]u8 = undefined;
    if (std.fmt.bufPrint(&buf, "{s}.H", .{tensor_name})) |k| {
        if (hf.root.getEntry(k)) |e| return try TensorEntry.parse(e.key_ptr.*, e.value_ptr.*);
    } else |_| {}
    if (std.mem.endsWith(u8, tensor_name, ".weight")) {
        const base = tensor_name[0 .. tensor_name.len - ".weight".len];
        if (hf.root.getEntry(base)) |e| return try TensorEntry.parse(e.key_ptr.*, e.value_ptr.*);
        if (std.fmt.bufPrint(&buf, "{s}.H", .{base})) |k| {
            if (hf.root.getEntry(k)) |e| return try TensorEntry.parse(e.key_ptr.*, e.value_ptr.*);
        } else |_| {}
    }
    return null;
}

/// Looks up a per-slice 2D Hessian for slice `sl` of a 3D tensor (`<name>.<sl>`, `<name>.<sl>.H`,
/// `<base>.<sl>`, `<base>.<sl>.H`, `<name>[<sl>]`, `<name>[<sl>].H`).
fn findSliceHessianEntry(hf: *const OpenedFile, tensor_name: []const u8, sl: usize) !?TensorEntry {
    var buf: [512]u8 = undefined;
    const fmts = [_][]const u8{ "{s}.{d}", "{s}.{d}.H", "{s}[{d}]", "{s}[{d}].H" };
    inline for (fmts) |fmt_str| {
        if (std.fmt.bufPrint(&buf, fmt_str, .{ tensor_name, sl })) |k| {
            if (hf.root.getEntry(k)) |e| return try TensorEntry.parse(e.key_ptr.*, e.value_ptr.*);
        } else |_| {}
    }
    if (std.mem.endsWith(u8, tensor_name, ".weight")) {
        const base = tensor_name[0 .. tensor_name.len - ".weight".len];
        inline for (fmts) |fmt_str| {
            if (std.fmt.bufPrint(&buf, fmt_str, .{ base, sl })) |k| {
                if (hf.root.getEntry(k)) |e| return try TensorEntry.parse(e.key_ptr.*, e.value_ptr.*);
            } else |_| {}
        }
    }
    return null;
}

fn padHessianF32(allocator: std.mem.Allocator, src: []const f32, orig_in: usize, pad_in: usize) ![]f32 {
    const dst = try allocator.alloc(f32, pad_in * pad_in);
    errdefer allocator.free(dst);
    @memset(dst, 0);
    var diag_sum: f64 = 0;
    for (0..orig_in) |i| {
        @memcpy(dst[i * pad_in ..][0..orig_in], src[i * orig_in ..][0..orig_in]);
        diag_sum += @max(src[i * orig_in + i], 0);
    }
    const pad_diag: f32 = if (diag_sum > 1e-20) @floatCast(diag_sum / @as(f64, @floatFromInt(orig_in))) else 1.0;
    for (orig_in..pad_in) |i| dst[i * pad_in + i] = pad_diag;
    return dst;
}

fn loadPaddedHessian(allocator: std.mem.Allocator, hf: *const OpenedFile, en: TensorEntry, orig_in: usize, pad_in: usize) ![]f32 {
    if (en.rank != 2 or en.shape[0] != orig_in or en.shape[1] != orig_in) return error.HessianShapeMismatch;
    const raw = try hf.readBytes(allocator, en);
    defer allocator.free(raw);
    const src = try allocator.alloc(f32, orig_in * orig_in);
    defer allocator.free(src);
    try decodeFloatToF32(en.dtype, raw, src);
    return padHessianF32(allocator, src, orig_in, pad_in);
}

/// Loads one `[orig_in, orig_in]` slice of a stacked 3D `[slices, orig_in, orig_in]` Hessian via positional pread.
fn loadPaddedHessianSlice(allocator: std.mem.Allocator, hf: *const OpenedFile, en: TensorEntry, slices: usize, sl: usize, orig_in: usize, pad_in: usize) ![]f32 {
    if (en.rank != 3 or en.shape[0] != slices or en.shape[1] != orig_in or en.shape[2] != orig_in or sl >= slices) {
        return error.HessianShapeMismatch;
    }
    const elem_bytes = try floatDtypeElemSize(en.dtype);
    const slice_elems = std.math.mul(usize, orig_in, orig_in) catch return error.HessianShapeMismatch;
    const slice_bytes = std.math.mul(usize, slice_elems, elem_bytes) catch return error.HessianShapeMismatch;
    const total_bytes = std.math.mul(u64, slices, slice_bytes) catch return error.HessianShapeMismatch;
    if (en.end - en.start != total_bytes) return error.HessianShapeMismatch;
    const rel_offset = std.math.mul(u64, sl, slice_bytes) catch return error.HessianShapeMismatch;
    const raw = try hf.readSliceBytes(allocator, en, rel_offset, slice_bytes);
    defer allocator.free(raw);
    const src = try allocator.alloc(f32, slice_elems);
    defer allocator.free(src);
    try decodeFloatToF32(en.dtype, raw, src);
    return padHessianF32(allocator, src, orig_in, pad_in);
}

/// Opens the per-shard Hessian file inside `hessians_dir` (`<dir>/<shard_name>`, falling back to
/// `<dir>/hessians.safetensors` if present, else `null`).
fn openShardHessians(allocator: std.mem.Allocator, io: std.Io, hessians_dir: []const u8, shard_name: []const u8) !?OpenedFile {
    const cwd = std.Io.Dir.cwd();
    const candidates = [_][]const u8{ shard_name, "hessians.safetensors" };
    for (candidates) |leaf| {
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ hessians_dir, leaf });
        defer allocator.free(path);
        if (cwd.statFile(io, path, .{})) |_| {
            return try OpenedFile.open(allocator, path);
        } else |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        }
    }
    return null;
}

/// Decodes one STQ matrix (either `pack` or `pair_major`) into `[pad_in, pad_out]` f32.
pub fn decodeMatrix(
    allocator: std.mem.Allocator,
    trellis_raw: []const u16,
    suh: []const u16,
    svh: []const u16,
    pad_in: usize,
    pad_out: usize,
    n: u32,
    dec: format.Decode,
    tile_order: format.TileOrder,
    dst: []f32,
) !void {
    const it = pad_in / 16;
    const ot = pad_out / 16;
    if (tile_order == .pair_major) {
        const unpacked = try allocator.alloc(u16, it * ot * n);
        defer allocator.free(unpacked);
        api.group_layout.tileMajorInverse(u16, unpacked, trellis_raw, it, ot, n);
        try api.linear.decodeDense(allocator, unpacked, suh, svh, pad_in, pad_out, n, dec, dst);
    } else {
        try api.linear.decodeDense(allocator, trellis_raw, suh, svh, pad_in, pad_out, n, dec, dst);
    }
}

fn openParentAndName(io: std.Io, path: []const u8) !struct { dir: std.Io.Dir, name: []const u8 } {
    const parent = std.fs.path.dirname(path);
    if (parent) |p| try io_util.makeDirPath(io, p);
    // The rename needs a syncable directory descriptor even for a bare filename.
    const dir = try std.Io.Dir.cwd().openDir(io, parent orelse ".", .{});
    return .{ .dir = dir, .name = std.fs.path.basename(path) };
}

test "stq_tensor: a bare quant or dequant filename has a syncable parent" {
    const t = std.testing;
    var target = try openParentAndName(t.io, "weights.stq.safetensors");
    defer target.dir.close(t.io);
    try t.expectEqualStrings("weights.stq.safetensors", target.name);
    try shard_mod.fullSyncDir(target.dir);
}

fn isDirectory(io: std.Io, path: []const u8) !bool {
    const cwd = std.Io.Dir.cwd();
    var d = cwd.openDir(io, path, .{}) catch |err| switch (err) {
        error.NotDir => return false,
        error.FileNotFound => return error.InputNotFound,
        else => return err,
    };
    d.close(io);
    return true;
}

fn collectSafetensorsInDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) ![][]u8 {
    var files = std.ArrayList([]u8).empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (std.mem.startsWith(u8, entry.name, ".")) continue;
        switch (entry.kind) {
            .file => {},
            // Hugging Face Hub snapshots link every shard into `blobs/`; accept links that
            // resolve to a regular file and skip dangling or directory targets.
            .sym_link => {
                const st = dir.statFile(io, entry.name, .{}) catch continue;
                if (st.kind != .file) continue;
            },
            else => continue,
        }
        const dup = try allocator.dupe(u8, entry.name);
        errdefer allocator.free(dup);
        try files.append(allocator, dup);
    }
    std.mem.sortUnstable([]u8, files.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return files.toOwnedSlice(allocator);
}

fn decEql(a: format.Decode, b: format.Decode) bool {
    return a.codebook == b.codebook and a.window == b.window and a.table == b.table;
}

fn quantizeOneFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    in_file: []const u8,
    out_dir: std.Io.Dir,
    out_name: []const u8,
    hf_opt: ?*const OpenedFile,
    recipe_rules: []const Rule,
    opts: Options,
    summary: *Summary,
    report: ?ReportFn,
    report_ctx: ?*anyopaque,
) !void {
    var src = try OpenedFile.open(allocator, in_file);
    defer src.close();
    const entries = try src.collectEntries(allocator);
    defer allocator.free(entries);

    const pm = opts.tile_order == .pair_major;
    var writer = StqShardWriter.init(allocator, out_name, pm);
    defer writer.deinit();

    var stq_meta = std.ArrayList(u8).empty;
    defer stq_meta.deinit(allocator);
    try stq_meta.append(allocator, '{');
    var stq_count: usize = 0;

    var widest_rate: format.Rate = opts.rate;
    var shard_dec: format.Decode = opts.dec;
    var mixed_dec = false;
    const trellis_suffix = if (pm) ".trellis_pm" else ".trellis";

    for (entries) |en| {
        const raw = try src.readBytesReported(allocator, en, report, report_ctx);
        defer allocator.free(raw);
        summary.bytes_before += raw.len;

        if (!shouldQuantize(en.name, en, opts)) {
            try writer.add(en.name, en.dtype, en.dims(), raw, false);
            summary.passthrough += 1;
            summary.bytes_after += raw.len;
            continue;
        }

        const spec = (try resolveTensorSpec(en.name, &opts, recipe_rules)) orelse {
            try writer.add(en.name, en.dtype, en.dims(), raw, false);
            summary.passthrough += 1;
            summary.bytes_after += raw.len;
            continue;
        };

        const is3d = en.rank == 3;
        const slices: usize = if (is3d) en.shape[0] else 1;
        const d0: usize = if (is3d) en.shape[1] else en.shape[0];
        const d1: usize = if (is3d) en.shape[2] else en.shape[1];
        const orig_out: usize = if (opts.transpose) d0 else d1;
        const orig_in: usize = if (opts.transpose) d1 else d0;
        const pad_in = alignUp(orig_in, format.HAD_DIM);
        const pad_out = alignUp(orig_out, format.HAD_DIM);
        const it = pad_in / 16;
        const ot = pad_out / 16;
        const n = spec.rate.n;
        const table_name: []const u8 = if (spec.dec.table) |tid|
            (codebook_tables.tableAt(tid, spec.dec.codebook) orelse return error.CodebookTableMismatch).name
        else
            "";

        const slice_elems = std.math.mul(usize, orig_in, orig_out) catch return error.ShapeMismatch;
        const elem_count = std.math.mul(usize, slices, slice_elems) catch return error.ShapeMismatch;
        const full_f32 = try allocator.alloc(f32, elem_count);
        defer allocator.free(full_f32);
        try decodeFloatToF32(en.dtype, raw, full_f32);

        const w_pad = try allocator.alloc(f32, pad_in * pad_out);
        defer allocator.free(w_pad);

        // Optional Hessian lookup (2D `[in, in]`, 3D stacked `[E, in, in]`, 3D shared `[in, in]`,
        // or 3D per-slice `<name>.<sl>{,.H}` / `<base>.<sl>{,.H}` / `<name>[<sl>]{,.H}`).
        var shared_h_pad: ?[]f32 = null;
        defer if (shared_h_pad) |hp| allocator.free(hp);
        var stacked_h_en: ?TensorEntry = null;
        if (hf_opt) |hf| {
            if (try findHessianEntry(hf, en.name)) |hen| {
                if (is3d and hen.rank == 3) {
                    if (hen.shape[0] != slices or hen.shape[1] != orig_in or hen.shape[2] != orig_in) {
                        return error.HessianShapeMismatch;
                    }
                    stacked_h_en = hen;
                } else {
                    shared_h_pad = try loadPaddedHessian(allocator, hf, hen, orig_in, pad_in);
                }
            }
        }

        const per_trellis = it * ot * n;
        const all_trellis = try allocator.alloc(u16, slices * per_trellis);
        defer allocator.free(all_trellis);
        const all_suh = try allocator.alloc(u16, slices * pad_in);
        defer allocator.free(all_suh);
        const all_svh = try allocator.alloc(u16, slices * pad_out);
        defer allocator.free(all_svh);

        var slice_hessians_used: usize = 0;
        for (0..slices) |sl| {
            const slice_f32 = full_f32[sl * orig_in * orig_out ..][0 .. orig_in * orig_out];
            loadPaddedMatrix(w_pad, slice_f32, orig_in, orig_out, pad_in, pad_out, opts.transpose);
            const owned_sname: ?[]u8 = if (is3d) try std.fmt.allocPrint(allocator, "{s}[{d}]", .{ en.name, sl }) else null;
            defer if (owned_sname) |sn| allocator.free(sn);
            const sname = owned_sname orelse en.name;

            var owned_slice_h: ?[]f32 = null;
            defer if (owned_slice_h) |hp| allocator.free(hp);
            var h_use: ?[]const f32 = shared_h_pad;
            if (h_use == null) if (hf_opt) |hf| {
                if (stacked_h_en) |hen| {
                    owned_slice_h = try loadPaddedHessianSlice(allocator, hf, hen, slices, sl, orig_in, pad_in);
                    h_use = owned_slice_h;
                } else if (is3d) {
                    if (try findSliceHessianEntry(hf, en.name, sl)) |shen| {
                        owned_slice_h = try loadPaddedHessian(allocator, hf, shen, orig_in, pad_in);
                        h_use = owned_slice_h;
                    }
                }
            };
            if (h_use != null) slice_hessians_used += 1;

            var q = if (h_use) |hp|
                try quantizeMatrixWithHessian(allocator, w_pad, hp, pad_in, pad_out, opts.seed, sname, spec.rate, spec.dec, opts.pin_pass)
            else
                try quantizeMatrixIdentity(allocator, w_pad, pad_in, pad_out, opts.seed, sname, spec.rate, spec.dec, opts.pin_pass);
            defer q.deinit(allocator);

            const dst_t = all_trellis[sl * per_trellis ..][0..per_trellis];
            if (pm) {
                api.group_layout.tileMajor(u16, dst_t, q.packed_out, it, ot, n);
            } else {
                @memcpy(dst_t, q.packed_out);
            }
            @memcpy(all_suh[sl * pad_in ..][0..pad_in], q.suh);
            @memcpy(all_svh[sl * pad_out ..][0..pad_out], q.svh);
        }
        if (slice_hessians_used > 0) summary.hessian_used += 1;

        const t_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ en.name, trellis_suffix });
        defer allocator.free(t_name);
        const suh_name = try std.fmt.allocPrint(allocator, "{s}.suh", .{en.name});
        defer allocator.free(suh_name);
        const svh_name = try std.fmt.allocPrint(allocator, "{s}.svh", .{en.name});
        defer allocator.free(svh_name);

        if (is3d) {
            if (pm) {
                try writer.add(t_name, "U16", &.{ slices, ot / 2, it, 2, n }, std.mem.sliceAsBytes(all_trellis), true);
            } else {
                try writer.add(t_name, "U16", &.{ slices, it, ot, n }, std.mem.sliceAsBytes(all_trellis), false);
            }
            try writer.add(suh_name, "F16", &.{ slices, pad_in }, std.mem.sliceAsBytes(all_suh), false);
            try writer.add(svh_name, "F16", &.{ slices, pad_out }, std.mem.sliceAsBytes(all_svh), false);
        } else {
            if (pm) {
                try writer.add(t_name, "U16", &.{ ot / 2, it, 2, n }, std.mem.sliceAsBytes(all_trellis), true);
            } else {
                try writer.add(t_name, "U16", &.{ it, ot, n }, std.mem.sliceAsBytes(all_trellis), false);
            }
            try writer.add(suh_name, "F16", &.{pad_in}, std.mem.sliceAsBytes(all_suh), false);
            try writer.add(svh_name, "F16", &.{pad_out}, std.mem.sliceAsBytes(all_svh), false);
        }

        const out_bytes: u64 = std.mem.sliceAsBytes(all_trellis).len + std.mem.sliceAsBytes(all_suh).len + std.mem.sliceAsBytes(all_svh).len;
        summary.bytes_after += out_bytes;
        summary.quantized += 1;

        if (stq_count == 0) {
            widest_rate = spec.rate;
            shard_dec = spec.dec;
        } else {
            if (spec.rate.n > widest_rate.n) widest_rate = spec.rate;
            if (!decEql(shard_dec, spec.dec)) mixed_dec = true;
        }

        if (stq_count > 0) try stq_meta.append(allocator, ',');
        try stq_meta.print(allocator, "{f}:{{\"orig_shape\":[", .{std.json.fmt(en.name, .{})});
        for (en.dims(), 0..) |d, di| try stq_meta.print(allocator, "{s}{d}", .{ if (di == 0) "" else ",", d });
        try stq_meta.print(allocator, "],\"padded_in\":{d},\"padded_out\":{d},\"n\":{d},\"codebook\":\"{s}\"", .{ pad_in, pad_out, n, @tagName(spec.dec.codebook) });
        if (table_name.len > 0) try stq_meta.print(allocator, ",\"table\":\"{s}\"", .{table_name});
        if (spec.dec.isPair1V2() or spec.dec.isPair1W18V3()) try stq_meta.print(allocator, ",\"codebook_digest\":\"{s}\"", .{codebook_tables.tables[spec.dec.table.?].digest});
        try stq_meta.print(allocator, ",\"window\":{d},\"tile_order\":\"{s}\",\"transposed\":{s}}}", .{
            spec.dec.window.effectiveForRate(spec.rate).bits(),
            if (pm) "pair_major" else "pack",
            if (opts.transpose) "true" else "false",
        });
        stq_count += 1;

        if (report) |rep| {
            var line_buf: [512]u8 = undefined;
            var rk_buf: [16]u8 = undefined;
            var h_buf: [32]u8 = undefined;
            const h_tag: []const u8 = if (slice_hessians_used == 0)
                "H=I"
            else if (slice_hessians_used == slices)
                "LDLQ(H)"
            else
                std.fmt.bufPrint(&h_buf, "LDLQ(H {d}/{d})", .{ slice_hessians_used, slices }) catch "LDLQ(H)";
            const line = std.fmt.bufPrint(&line_buf, "{s}: {d}x{d}{s} -> {s} K={s} {s} ({s}, {d:.2}x)", .{
                en.name,
                orig_out,
                orig_in,
                if (is3d) " (3D)" else "",
                @tagName(spec.dec.codebook),
                spec.rate.kText(&rk_buf),
                h_tag,
                if (pm) "pair_major" else "pack",
                @as(f64, @floatFromInt(raw.len)) / @as(f64, @floatFromInt(@max(out_bytes, 1))),
            }) catch "";
            if (line.len > 0) rep(report_ctx, line);
        }
    }
    try stq_meta.append(allocator, '}');

    var k_buf: [16]u8 = undefined;
    const k_str = widest_rate.kText(&k_buf);
    const shard_table: ?*const codebook_tables.Table = if (shard_dec.table) |tid|
        (codebook_tables.tableAt(tid, shard_dec.codebook) orelse return error.CodebookTableMismatch)
    else
        null;
    const shard_table_name: []const u8 = if (shard_table) |tb| tb.name else "";
    const shard_table_digest: []const u8 = if (shard_table) |tb| tb.digest else "";
    const win_str = shard_dec.window.text();

    var meta_pairs = std.ArrayList([2][]const u8).empty;
    defer meta_pairs.deinit(allocator);
    if (mixed_dec) {
        try meta_pairs.append(allocator, .{ "format", "stq" });
        try meta_pairs.append(allocator, .{ "stq_version", stq_version });
        try meta_pairs.append(allocator, .{ "codebook", "mixed" });
    } else {
        try meta_pairs.append(allocator, .{ "format", shard_mod.formatName(shard_dec.codebook) });
        try meta_pairs.append(allocator, .{ "stq_version", stq_version });
        try meta_pairs.append(allocator, .{ "codebook", @tagName(shard_dec.codebook) });
        if (shard_table_name.len > 0) try meta_pairs.append(allocator, .{ "codebook_table", shard_table_name });
        if (shard_table_digest.len > 0) try meta_pairs.append(allocator, .{ "codebook_digest", shard_table_digest });
        try meta_pairs.append(allocator, .{ "window", win_str });
    }
    try meta_pairs.append(allocator, .{ "k", k_str });
    try meta_pairs.append(allocator, .{ "tile_order", if (pm) "pair_major" else "pack" });
    try meta_pairs.append(allocator, .{ "encoder", opts.version });
    try meta_pairs.append(allocator, .{ "stq_tensors", stq_meta.items });

    // Preserve non-STQ metadata keys from source shard (never carry stale codec keys into mixed shards).
    if (src.root.get("__metadata__")) |mv| if (mv == .object) {
        var mit = mv.object.iterator();
        while (mit.next()) |kv| {
            if (kv.value_ptr.* != .string) continue;
            const k = kv.key_ptr.*;
            if (std.mem.eql(u8, k, "codebook_table") or
                std.mem.eql(u8, k, "codebook_digest") or
                std.mem.eql(u8, k, "window"))
            {
                continue;
            }
            var dup = false;
            for (meta_pairs.items) |existing| if (std.mem.eql(u8, existing[0], k)) {
                dup = true;
                break;
            };
            if (!dup) try meta_pairs.append(allocator, .{ k, kv.value_ptr.string });
        }
    };

    try writer.flush(io, out_dir, out_name, meta_pairs.items);
    summary.shards += 1;
}

fn dequantizeOneFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    in_file: []const u8,
    out_dir: std.Io.Dir,
    out_name: []const u8,
    opts: Options,
    summary: *Summary,
    report: ?ReportFn,
    report_ctx: ?*anyopaque,
) !void {
    var src = try OpenedFile.open(allocator, in_file);
    defer src.close();
    const stq_json = src.metadataString("stq_tensors") orelse return error.BadStqMetadata;
    const parsed_meta = std.json.parseFromSlice(std.json.Value, allocator, stq_json, .{}) catch return error.BadStqMetadata;
    defer parsed_meta.deinit();
    if (parsed_meta.value != .object) return error.BadStqMetadata;

    var consumed = std.StringHashMap(void).init(allocator);
    defer consumed.deinit();

    var writer = StqShardWriter.init(allocator, out_name, false);
    defer writer.deinit();

    const stamp = ShardStamp.from(&src);
    var mit = parsed_meta.value.object.iterator();
    while (mit.next()) |kv| {
        const name = kv.key_ptr.*;
        const meta = try StqTensorMeta.parse(kv.value_ptr.*);
        const dec = try meta.decodeSpec(stamp);

        const t_suffix = if (meta.tile_order == .pair_major) ".trellis_pm" else ".trellis";
        const t_key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ name, t_suffix });
        defer allocator.free(t_key);
        const suh_key = try std.fmt.allocPrint(allocator, "{s}.suh", .{name});
        defer allocator.free(suh_key);
        const svh_key = try std.fmt.allocPrint(allocator, "{s}.svh", .{name});
        defer allocator.free(svh_key);

        const t_entry = src.root.getEntry(t_key) orelse return error.MissingStqTensor;
        const suh_entry = src.root.getEntry(suh_key) orelse return error.MissingStqTensor;
        const svh_entry = src.root.getEntry(svh_key) orelse return error.MissingStqTensor;
        const t_en = try TensorEntry.parse(t_entry.key_ptr.*, t_entry.value_ptr.*);
        const suh_en = try TensorEntry.parse(suh_entry.key_ptr.*, suh_entry.value_ptr.*);
        const svh_en = try TensorEntry.parse(svh_entry.key_ptr.*, svh_entry.value_ptr.*);

        try consumed.put(t_entry.key_ptr.*, {});
        try consumed.put(suh_entry.key_ptr.*, {});
        try consumed.put(svh_entry.key_ptr.*, {});

        const t_bytes = try src.readBytesReported(allocator, t_en, report, report_ctx);
        defer allocator.free(t_bytes);
        const suh_bytes = try src.readBytesReported(allocator, suh_en, report, report_ctx);
        defer allocator.free(suh_bytes);
        const svh_bytes = try src.readBytesReported(allocator, svh_en, report, report_ctx);
        defer allocator.free(svh_bytes);
        summary.bytes_before += t_bytes.len + suh_bytes.len + svh_bytes.len;

        if (t_bytes.len % @sizeOf(u16) != 0 or suh_bytes.len % @sizeOf(u16) != 0 or svh_bytes.len % @sizeOf(u16) != 0) {
            return error.ShapeMismatch;
        }
        const t_u16: []const u16 = std.mem.bytesAsSlice(u16, t_bytes);
        const suh_u16: []const u16 = std.mem.bytesAsSlice(u16, suh_bytes);
        const svh_u16: []const u16 = std.mem.bytesAsSlice(u16, svh_bytes);

        const is3d = meta.orig_rank == 3;
        const slices: usize = if (is3d) meta.orig_shape[0] else 1;
        const d0: usize = if (is3d) meta.orig_shape[1] else meta.orig_shape[0];
        const d1: usize = if (is3d) meta.orig_shape[2] else meta.orig_shape[1];
        const orig_out: usize = if (meta.transposed) d0 else d1;
        const orig_in: usize = if (meta.transposed) d1 else d0;
        const tiles_grid = std.math.mul(usize, meta.padded_in / 16, meta.padded_out / 16) catch return error.ShapeMismatch;
        const per_t = std.math.mul(usize, tiles_grid, meta.n) catch return error.ShapeMismatch;
        const total_t = std.math.mul(usize, slices, per_t) catch return error.ShapeMismatch;
        const total_suh = std.math.mul(usize, slices, meta.padded_in) catch return error.ShapeMismatch;
        const total_svh = std.math.mul(usize, slices, meta.padded_out) catch return error.ShapeMismatch;
        if (t_u16.len != total_t or suh_u16.len != total_suh or svh_u16.len != total_svh) {
            return error.ShapeMismatch;
        }

        const pad_elems = std.math.mul(usize, meta.padded_in, meta.padded_out) catch return error.ShapeMismatch;
        const orig_slice_elems = std.math.mul(usize, orig_in, orig_out) catch return error.ShapeMismatch;
        const full_elems = std.math.mul(usize, slices, orig_slice_elems) catch return error.ShapeMismatch;
        const recon_pad = try allocator.alloc(f32, pad_elems);
        defer allocator.free(recon_pad);
        const full_f32 = try allocator.alloc(f32, full_elems);
        defer allocator.free(full_f32);

        for (0..slices) |sl| {
            try decodeMatrix(
                allocator,
                t_u16[sl * per_t ..][0..per_t],
                suh_u16[sl * meta.padded_in ..][0..meta.padded_in],
                svh_u16[sl * meta.padded_out ..][0..meta.padded_out],
                meta.padded_in,
                meta.padded_out,
                meta.n,
                dec,
                meta.tile_order,
                recon_pad,
            );
            unpadMatrix(full_f32[sl * orig_in * orig_out ..][0 .. orig_in * orig_out], recon_pad, orig_in, orig_out, meta.padded_in, meta.padded_out, meta.transposed);
        }

        const out_bytes = try encodeF32ToDtype(allocator, opts.out_dtype, full_f32);
        defer allocator.free(out_bytes);
        try writer.add(name, outDtypeTag(opts.out_dtype), meta.orig_shape[0..meta.orig_rank], out_bytes, false);
        summary.bytes_after += out_bytes.len;
        summary.quantized += 1;
    }

    // Copy non-STQ passthrough tensors, omitting alignment pad tensors.
    const entries = try src.collectEntries(allocator);
    defer allocator.free(entries);
    for (entries) |en| {
        if (consumed.contains(en.name) or std.mem.startsWith(u8, en.name, pad_prefix)) continue;
        const raw = try src.readBytesReported(allocator, en, report, report_ctx);
        defer allocator.free(raw);
        try writer.add(en.name, en.dtype, en.dims(), raw, false);
        summary.bytes_before += raw.len;
        summary.bytes_after += raw.len;
        summary.passthrough += 1;
    }

    try writer.flush(io, out_dir, out_name, &.{.{ "dequantized_from", "stq" }});
    summary.shards += 1;
}

fn verifyOneFile(
    allocator: std.mem.Allocator,
    src_file: []const u8,
    stq_file: []const u8,
    sse_total: *f64,
    energy_total: *f64,
    summary: *Summary,
    report: ?ReportFn,
    report_ctx: ?*anyopaque,
) !void {
    var src = try OpenedFile.open(allocator, src_file);
    defer src.close();
    var stq = try OpenedFile.open(allocator, stq_file);
    defer stq.close();

    const stq_json = stq.metadataString("stq_tensors") orelse return error.BadStqMetadata;
    const parsed_meta = std.json.parseFromSlice(std.json.Value, allocator, stq_json, .{}) catch return error.BadStqMetadata;
    defer parsed_meta.deinit();
    if (parsed_meta.value != .object) return error.BadStqMetadata;

    const stamp = ShardStamp.from(&stq);
    var mit = parsed_meta.value.object.iterator();
    while (mit.next()) |kv| {
        const name = kv.key_ptr.*;
        const meta = try StqTensorMeta.parse(kv.value_ptr.*);
        const dec = try meta.decodeSpec(stamp);

        const src_val = src.root.get(name) orelse return error.MissingStqTensor;
        const src_en = try TensorEntry.parse(name, src_val);
        const src_bytes = try src.readBytesReported(allocator, src_en, report, report_ctx);
        defer allocator.free(src_bytes);

        const t_suffix = if (meta.tile_order == .pair_major) ".trellis_pm" else ".trellis";
        const t_key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ name, t_suffix });
        defer allocator.free(t_key);
        const suh_key = try std.fmt.allocPrint(allocator, "{s}.suh", .{name});
        defer allocator.free(suh_key);
        const svh_key = try std.fmt.allocPrint(allocator, "{s}.svh", .{name});
        defer allocator.free(svh_key);

        const t_en = try TensorEntry.parse(t_key, stq.root.get(t_key) orelse return error.MissingStqTensor);
        const suh_en = try TensorEntry.parse(suh_key, stq.root.get(suh_key) orelse return error.MissingStqTensor);
        const svh_en = try TensorEntry.parse(svh_key, stq.root.get(svh_key) orelse return error.MissingStqTensor);

        const t_bytes = try stq.readBytesReported(allocator, t_en, report, report_ctx);
        defer allocator.free(t_bytes);
        const suh_bytes = try stq.readBytesReported(allocator, suh_en, report, report_ctx);
        defer allocator.free(suh_bytes);
        const svh_bytes = try stq.readBytesReported(allocator, svh_en, report, report_ctx);
        defer allocator.free(svh_bytes);

        if (t_bytes.len % @sizeOf(u16) != 0 or suh_bytes.len % @sizeOf(u16) != 0 or svh_bytes.len % @sizeOf(u16) != 0) {
            return error.ShapeMismatch;
        }
        const t_u16: []const u16 = std.mem.bytesAsSlice(u16, t_bytes);
        const suh_u16: []const u16 = std.mem.bytesAsSlice(u16, suh_bytes);
        const svh_u16: []const u16 = std.mem.bytesAsSlice(u16, svh_bytes);

        const is3d = meta.orig_rank == 3;
        const slices: usize = if (is3d) meta.orig_shape[0] else 1;
        const d0: usize = if (is3d) meta.orig_shape[1] else meta.orig_shape[0];
        const d1: usize = if (is3d) meta.orig_shape[2] else meta.orig_shape[1];
        const orig_out: usize = if (meta.transposed) d0 else d1;
        const orig_in: usize = if (meta.transposed) d1 else d0;
        const tiles_grid = std.math.mul(usize, meta.padded_in / 16, meta.padded_out / 16) catch return error.ShapeMismatch;
        const per_t = std.math.mul(usize, tiles_grid, meta.n) catch return error.ShapeMismatch;
        const total_t = std.math.mul(usize, slices, per_t) catch return error.ShapeMismatch;
        const total_suh = std.math.mul(usize, slices, meta.padded_in) catch return error.ShapeMismatch;
        const total_svh = std.math.mul(usize, slices, meta.padded_out) catch return error.ShapeMismatch;
        if (t_u16.len != total_t or suh_u16.len != total_suh or svh_u16.len != total_svh) {
            return error.ShapeMismatch;
        }

        const pad_elems = std.math.mul(usize, meta.padded_in, meta.padded_out) catch return error.ShapeMismatch;
        const orig_slice_elems = std.math.mul(usize, orig_in, orig_out) catch return error.ShapeMismatch;
        const full_elems = std.math.mul(usize, slices, orig_slice_elems) catch return error.ShapeMismatch;

        const src_f32 = try allocator.alloc(f32, full_elems);
        defer allocator.free(src_f32);
        try decodeFloatToF32(src_en.dtype, src_bytes, src_f32);

        const recon_pad = try allocator.alloc(f32, pad_elems);
        defer allocator.free(recon_pad);
        const recon_f32 = try allocator.alloc(f32, full_elems);
        defer allocator.free(recon_f32);

        for (0..slices) |sl| {
            try decodeMatrix(
                allocator,
                t_u16[sl * per_t ..][0..per_t],
                suh_u16[sl * meta.padded_in ..][0..meta.padded_in],
                svh_u16[sl * meta.padded_out ..][0..meta.padded_out],
                meta.padded_in,
                meta.padded_out,
                meta.n,
                dec,
                meta.tile_order,
                recon_pad,
            );
            unpadMatrix(recon_f32[sl * orig_in * orig_out ..][0 .. orig_in * orig_out], recon_pad, orig_in, orig_out, meta.padded_in, meta.padded_out, meta.transposed);
        }

        var sse: f64 = 0;
        var energy: f64 = 0;
        var max_abs: f32 = 0;
        for (src_f32, recon_f32) |a, b| {
            const d = a - b;
            sse += @as(f64, d) * @as(f64, d);
            energy += @as(f64, a) * @as(f64, a);
            max_abs = @max(max_abs, @abs(d));
        }
        sse_total.* += sse;
        energy_total.* += energy;
        summary.max_abs_err = @max(summary.max_abs_err, max_abs);
        summary.bytes_before += src_bytes.len;
        const stq_sz: u64 = t_bytes.len + suh_bytes.len + svh_bytes.len;
        summary.bytes_after += stq_sz;
        summary.quantized += 1;

        if (report) |rep| {
            const nmse = if (energy > 0) sse / energy else 0;
            var line_buf: [512]u8 = undefined;
            const line = std.fmt.bufPrint(&line_buf, "{s}: nmse={d:.6} max_err={d:.5} ratio={d:.2}x", .{
                name,
                nmse,
                max_abs,
                @as(f64, @floatFromInt(src_bytes.len)) / @as(f64, @floatFromInt(@max(stq_sz, 1))),
            }) catch "";
            if (line.len > 0) rep(report_ctx, line);
        }
    }
    summary.shards += 1;
}

/// Executes `bento quant` / `dequant` / `verify` (quantize, dequantize, or verify) on a file or sharded directory.
pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: Options, report: ?ReportFn, report_ctx: ?*anyopaque) !Summary {
    const cwd = std.Io.Dir.cwd();
    const in_is_dir = try isDirectory(io, opts.in_path);

    if (opts.mode != .verify and std.mem.eql(u8, opts.in_path, opts.out_path)) {
        return error.SameInOutPath;
    }

    var recipe_storage: ?Recipe = null;
    defer if (recipe_storage) |*rec| rec.deinit();
    if (opts.mode == .quantize and opts.recipe_path.len > 0) {
        const text = cwd.readFileAlloc(io, opts.recipe_path, allocator, .limited(16 << 20)) catch return error.SourceOpenFailed;
        defer allocator.free(text);
        recipe_storage = try parseRecipeJson(allocator, text);
    }
    const recipe_rules: []const Rule = if (recipe_storage) |rec| rec.rules else &.{};
    if (opts.mode == .quantize) {
        for (recipe_rules) |r| if (!r.skip) {
            _ = try resolveRuleSpec(r, opts.rate, opts.ruleBase(r));
        };
        for (opts.rules) |r| if (!r.skip) {
            _ = try resolveRuleSpec(r, opts.rate, opts.ruleBase(r));
        };
    }

    var summary = Summary{};
    var hf_storage: ?OpenedFile = null;
    defer if (hf_storage) |*hf| hf.close();
    var hessians_is_dir = false;
    if (opts.mode == .quantize and opts.hessians_path.len > 0) {
        hessians_is_dir = try isDirectory(io, opts.hessians_path);
        if (!hessians_is_dir) {
            hf_storage = try OpenedFile.open(allocator, opts.hessians_path);
        }
    }
    const hf_single: ?*const OpenedFile = if (hf_storage) |*hf| hf else null;

    if (opts.mode == .verify) {
        const stq_is_dir = try isDirectory(io, opts.stq_path);
        if (in_is_dir != stq_is_dir) return error.ShapeMismatch;
        var sse_total: f64 = 0;
        var energy_total: f64 = 0;
        if (in_is_dir) {
            var in_dir = try cwd.openDir(io, opts.in_path, .{ .iterate = true });
            defer in_dir.close(io);
            const files = try collectSafetensorsInDir(allocator, io, in_dir);
            defer {
                for (files) |f| allocator.free(f);
                allocator.free(files);
            }
            if (files.len == 0) return error.InputDirEmpty;
            for (files) |fname| {
                const sf = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.in_path, fname });
                defer allocator.free(sf);
                const qf = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.stq_path, fname });
                defer allocator.free(qf);
                try verifyOneFile(allocator, sf, qf, &sse_total, &energy_total, &summary, report, report_ctx);
            }
        } else {
            try verifyOneFile(allocator, opts.in_path, opts.stq_path, &sse_total, &energy_total, &summary, report, report_ctx);
        }
        summary.weighted_nmse = if (energy_total > 0) sse_total / energy_total else 0;
        return summary;
    }

    if (!in_is_dir) {
        var target = try openParentAndName(io, opts.out_path);
        defer target.dir.close(io);
        if (target.dir.statFile(io, target.name, .{})) |_| return error.OutputExists else |_| {}
        if (opts.mode == .quantize) {
            var shard_hf: ?OpenedFile = if (hessians_is_dir) try openShardHessians(allocator, io, opts.hessians_path, std.fs.path.basename(opts.in_path)) else null;
            defer if (shard_hf) |*hf| hf.close();
            const hf_ptr: ?*const OpenedFile = if (shard_hf) |*hf| hf else hf_single;
            try quantizeOneFile(allocator, io, opts.in_path, target.dir, target.name, hf_ptr, recipe_rules, opts, &summary, report, report_ctx);
        } else {
            try dequantizeOneFile(allocator, io, opts.in_path, target.dir, target.name, opts, &summary, report, report_ctx);
        }
        return summary;
    }

    // Sharded directory mode.
    var in_dir = try cwd.openDir(io, opts.in_path, .{ .iterate = true });
    defer in_dir.close(io);
    const files = try collectSafetensorsInDir(allocator, io, in_dir);
    defer {
        for (files) |f| allocator.free(f);
        allocator.free(files);
    }
    if (files.len == 0) return error.InputDirEmpty;

    try io_util.makeDirPath(io, opts.out_path);
    var out_dir = try cwd.openDir(io, opts.out_path, .{ .iterate = true });
    defer out_dir.close(io);
    {
        var it = out_dir.iterate();
        if (try it.next(io) != null) return error.OutputExists;
    }

    var index_entries = std.ArrayList(pack.IndexEntry).empty;
    defer {
        for (index_entries.items) |e| {
            allocator.free(e.tensor);
            allocator.free(e.file);
        }
        index_entries.deinit(allocator);
    }
    var total_size: u64 = 0;

    for (files) |fname| {
        const in_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.in_path, fname });
        defer allocator.free(in_file);
        if (opts.mode == .quantize) {
            var shard_hf: ?OpenedFile = if (hessians_is_dir) try openShardHessians(allocator, io, opts.hessians_path, fname) else null;
            defer if (shard_hf) |*hf| hf.close();
            const hf_ptr: ?*const OpenedFile = if (shard_hf) |*hf| hf else hf_single;
            try quantizeOneFile(allocator, io, in_file, out_dir, fname, hf_ptr, recipe_rules, opts, &summary, report, report_ctx);
        } else {
            try dequantizeOneFile(allocator, io, in_file, out_dir, fname, opts, &summary, report, report_ctx);
        }
        const out_file_z = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ opts.out_path, fname }, 0);
        defer allocator.free(out_file_z);
        total_size += try pack.appendShardEntries(allocator, out_file_z, fname, &index_entries);
        try pack.appendPadEntries(allocator, out_file_z, fname, &index_entries);
    }

    // Write fresh model.safetensors.index.json when multiple shards or source had an index.
    const had_index = if (in_dir.statFile(io, "model.safetensors.index.json", .{})) |_| true else |_| false;
    if (files.len > 1 or had_index) {
        const idx_json = try pack.buildIndex(allocator, index_entries.items, total_size);
        defer allocator.free(idx_json);
        try shard_mod.writeAtomicSynced(io, out_dir, "model.safetensors.index.json", idx_json);
    }
    return summary;
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "stq_tensor: globMatch handles wildcards and exact matches" {
    const t = std.testing;
    try t.expect(globMatch("*.weight", "layers.0.mlp.down_proj.weight"));
    try t.expect(!globMatch("*.weight", "layers.0.mlp.down_proj.bias"));
    try t.expect(globMatch("layers.*.mlp.*", "layers.12.mlp.gate_proj.weight"));
    try t.expect(globMatch("a?c", "abc"));
    try t.expect(!globMatch("a?c", "abbc"));
    try t.expect(globMatch("*", ""));
}

test "stq_tensor: quantize (pair_major + pack), verify, and dequantize round-trip on non-128 and 3D tensors" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_abs = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    // Build a source safetensors with:
    //  1. 2D BF16 non-multiple-of-128 weight [140, 200] (PyTorch [out, in])
    //  2. 3D F16 batched weight [2, 128, 128]
    //  3. 1D F32 norm [140] (must pass through untouched)
    var prng = std.Random.DefaultPrng.init(0x57C01234);
    const rnd = prng.random();

    const w2_f32 = try t.allocator.alloc(f32, 140 * 200);
    defer t.allocator.free(w2_f32);
    for (w2_f32) |*v| v.* = rnd.floatNorm(f32) * 0.04;
    const w2_bf16 = try encodeF32ToDtype(t.allocator, .bf16, w2_f32);
    defer t.allocator.free(w2_bf16);

    const w3_f32 = try t.allocator.alloc(f32, 2 * 128 * 128);
    defer t.allocator.free(w3_f32);
    for (w3_f32) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    const w3_f16 = try encodeF32ToDtype(t.allocator, .f16, w3_f32);
    defer t.allocator.free(w3_f16);

    const norm_f32 = try t.allocator.alloc(f32, 140);
    defer t.allocator.free(norm_f32);
    for (norm_f32, 0..) |*v, i| v.* = 1.0 + @as(f32, @floatFromInt(i)) * 0.01;

    {
        var sw = StqShardWriter.init(t.allocator, "src.safetensors", false);
        defer sw.deinit();
        try sw.add("proj.weight", "BF16", &.{ 140, 200 }, w2_bf16, false);
        try sw.add("experts.weight", "F16", &.{ 2, 128, 128 }, w3_f16, false);
        try sw.add("norm.weight", "F32", &.{140}, std.mem.sliceAsBytes(norm_f32), false);
        try sw.flush(io, tmp.dir, "src.safetensors", &.{});
    }

    const src_path = try std.fmt.allocPrint(t.allocator, "{s}/src.safetensors", .{tmp_abs});
    defer t.allocator.free(src_path);

    const spec1_tid = codebook_tables.indexOf("spec1-w16");
    const pair1_tid = codebook_tables.indexOf("pair1-w16-v1");

    const cases = [_]struct {
        tag: []const u8,
        dec: format.Decode,
        rate: format.Rate,
        order: format.TileOrder,
        max_nmse: f64,
    }{
        .{ .tag = "spec1_pm", .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_tid }, .rate = .{ .n = 64 }, .order = .pair_major, .max_nmse = 0.012 },
        .{ .tag = "pair1_w18", .dec = .{ .codebook = .pair1, .window = .w18, .table = codebook_tables.indexOf("pair1-w18-v3") }, .rate = .{ .n = 38 }, .order = .pair_major, .max_nmse = 0.10 },
        .{ .tag = "pair1_pack", .dec = .{ .codebook = .pair1, .window = .w16, .table = pair1_tid }, .rate = .{ .n = 32 }, .order = .pack, .max_nmse = 0.11 },
    };

    for (cases) |c| {
        const stq_path = try std.fmt.allocPrint(t.allocator, "{s}/{s}.stq.safetensors", .{ tmp_abs, c.tag });
        defer t.allocator.free(stq_path);
        const dq_path = try std.fmt.allocPrint(t.allocator, "{s}/{s}.deq.safetensors", .{ tmp_abs, c.tag });
        defer t.allocator.free(dq_path);

        const qsum = try run(t.allocator, io, .{
            .mode = .quantize,
            .in_path = src_path,
            .out_path = stq_path,
            .rate = c.rate,
            .dec = c.dec,
            .tile_order = c.order,
            .pin_pass = 64,
            .min_numel = 1024,
        }, null, null);
        try t.expectEqual(@as(usize, 2), qsum.quantized);
        try t.expectEqual(@as(usize, 1), qsum.passthrough);
        try t.expect(qsum.bytes_after < qsum.bytes_before);

        // Verify pair_major writes `.trellis_pm` at 16 KiB aligned data offset.
        if (c.order == .pair_major) {
            var opened = try OpenedFile.open(t.allocator, stq_path);
            defer opened.close();
            try t.expectEqualStrings("pair_major", opened.metadataString("tile_order").?);
            try t.expectEqual(@as(u64, 0), (8 + opened.header_len) % page);
            const pm_en = try TensorEntry.parse("proj.weight.trellis_pm", opened.root.get("proj.weight.trellis_pm").?);
            try t.expectEqual(@as(u64, 0), pm_en.start % page);
            try t.expectEqualSlices(usize, &.{ 8, 16, 2, c.rate.n }, pm_en.dims());
        }

        // Verify NMSE is bounded and finite.
        const vsum = try run(t.allocator, io, .{
            .mode = .verify,
            .in_path = src_path,
            .stq_path = stq_path,
        }, null, null);
        try t.expectEqual(@as(usize, 2), vsum.quantized);
        try t.expect(std.math.isFinite(vsum.weighted_nmse) and vsum.weighted_nmse < c.max_nmse);

        // Dequantize back to F32 and check exact shapes + passthrough norm preserved bit-exact.
        const dsum = try run(t.allocator, io, .{
            .mode = .dequantize,
            .in_path = stq_path,
            .out_path = dq_path,
            .out_dtype = .f32,
        }, null, null);
        try t.expectEqual(@as(usize, 2), dsum.quantized);
        try t.expectEqual(@as(usize, 1), dsum.passthrough);

        var dq = try OpenedFile.open(t.allocator, dq_path);
        defer dq.close();
        const p2 = try TensorEntry.parse("proj.weight", dq.root.get("proj.weight").?);
        try t.expectEqualSlices(usize, &.{ 140, 200 }, p2.dims());
        const p3 = try TensorEntry.parse("experts.weight", dq.root.get("experts.weight").?);
        try t.expectEqualSlices(usize, &.{ 2, 128, 128 }, p3.dims());
        const pn = try TensorEntry.parse("norm.weight", dq.root.get("norm.weight").?);
        const pn_bytes = try dq.readBytes(t.allocator, pn);
        defer t.allocator.free(pn_bytes);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(norm_f32), pn_bytes);
    }

    // Hessian-calibrated LDLQ path on the non-128 2D tensor [140, 200] (H is [200, 200] F32).
    const h200 = try t.allocator.alloc(f32, 200 * 200);
    defer t.allocator.free(h200);
    @memset(h200, 0);
    for (0..200) |i| h200[i * 200 + i] = 1.0 + @as(f32, @floatFromInt(i % 16)) * 0.25;
    {
        var hw = StqShardWriter.init(t.allocator, "grams.safetensors", false);
        defer hw.deinit();
        try hw.add("proj.H", "F32", &.{ 200, 200 }, std.mem.sliceAsBytes(h200), false);
        try hw.flush(io, tmp.dir, "grams.safetensors", &.{});
    }
    const h_path = try std.fmt.allocPrint(t.allocator, "{s}/grams.safetensors", .{tmp_abs});
    defer t.allocator.free(h_path);
    const stq_h_path = try std.fmt.allocPrint(t.allocator, "{s}/hess_pm.stq.safetensors", .{tmp_abs});
    defer t.allocator.free(stq_h_path);

    const hsum = try run(t.allocator, io, .{
        .mode = .quantize,
        .in_path = src_path,
        .out_path = stq_h_path,
        .hessians_path = h_path,
        .rate = .{ .n = 64 },
        .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_tid },
        .tile_order = .pair_major,
        .pin_pass = 64,
        .min_numel = 1024,
    }, null, null);
    try t.expectEqual(@as(usize, 2), hsum.quantized);
    try t.expectEqual(@as(usize, 1), hsum.hessian_used);
    const hvsum = try run(t.allocator, io, .{
        .mode = .verify,
        .in_path = src_path,
        .stq_path = stq_h_path,
    }, null, null);
    try t.expect(std.math.isFinite(hvsum.weighted_nmse) and hvsum.weighted_nmse < 0.012);
}

test "R2L-07: StqTensorMeta.parse and decodeSpec reject invalid codebook, table, rate, and overflowing n" {
    const t = std.testing;
    const decode_bad = [_][]const u8{
        // 1. spec1 without table
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":64,"codebook":"spec1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 2. std1 with n=96 (table only covers n=24..64)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":96,"codebook":"std1","table":"std1","window":15,"tile_order":"pack","transposed":true}
        ,
        // 3. pair1 with n=96 (PAIR1 only covers n=24..64)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":96,"codebook":"pair1","table":"pair1-w16-v1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 4. spec1 paired with std1 table (codebook mismatch)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":64,"codebook":"spec1","table":"std1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 5. pair1 with n=16 and no table
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":16,"codebook":"pair1","window":16,"tile_order":"pack","transposed":true}
        ,
        // 6. pair1 table with wrong window (w15 instead of w16)
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":64,"codebook":"pair1","table":"pair1-w16-v1","window":15,"tile_order":"pack","transposed":true}
        ,
    };
    for (decode_bad) |json| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
        defer parsed.deinit();
        const meta = try StqTensorMeta.parse(parsed.value);
        try t.expect(if (meta.decodeSpec(.{})) |_| false else |_| true);
    }

    // Overflowing `n` (> maxInt(u32)) must return error.BadStqMetadata instead of @intCast panic.
    const overflow_n =
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":1099511627776,"codebook":"spec1","table":"spec1-w16","window":16,"tile_order":"pack","transposed":true}
    ;
    const parsed_ovf = try std.json.parseFromSlice(std.json.Value, t.allocator, overflow_n, .{});
    defer parsed_ovf.deinit();
    try expectError(error.BadStqMetadata, StqTensorMeta.parse(parsed_ovf.value));

    // Odd byte length in decodeFloatToF32 must return ShapeMismatch instead of bytesAsSlice panic.
    var odd_buf align(8) = [_]u8{ 0, 1, 2 };
    var dst_f32: [1]f32 = undefined;
    try expectError(error.ShapeMismatch, decodeFloatToF32("BF16", &odd_buf, &dst_f32));
    try expectError(error.ShapeMismatch, decodeFloatToF32("F32", &odd_buf, &dst_f32));
}

test "stq_tensor: parseRuleSpec, parseRecipeJson, and resolveTensorSpec handle mixed rules, precedence, skip, and validation" {
    const t = std.testing;

    // CLI rule specs.
    const r1 = try parseRuleSpec("*lm_head*=6:spec1");
    try t.expectEqualStrings("*lm_head*", r1.pattern);
    try t.expect(!r1.skip);
    try t.expectEqual(@as(u32, 96), r1.rate.?.n);
    try t.expectEqual(format.Codebook.spec1, r1.codebook.?);

    const r2 = try parseRuleSpec("*self_attn*=5:spec1:spec1-w15");
    try t.expectEqual(@as(u32, 80), r2.rate.?.n);
    try t.expectEqualStrings("spec1-w15", r2.table_name);

    const r3 = try parseRuleSpec("*router*=skip");
    try t.expect(r3.skip);

    for ([_][]const u8{ "", "noequals", "=4", "a=", "a=9", "a=4:bogus", "a=4:spec1:", "a=4:spec1:spec1-w16:extra" }) |bad| {
        try expectError(error.BadStqRecipe, parseRuleSpec(bad));
    }

    // JSON recipe parsing and precedence (last match wins; CLI rules override recipe rules).
    const recipe_json =
        \\{
        \\  "rules": [
        \\    {"match": "layers.*.experts.up_proj", "k": 3, "codebook": "pair1"},
        \\    {"match": "layers.1.experts.up_proj", "k": 2, "codebook": "pair1"},
        \\    {"match": "*self_attn*", "k": 5, "codebook": "spec1", "window": 15},
        \\    {"match": "*lm_head*", "k": 6, "codebook": "spec1"},
        \\    {"match": "*gate_kernel*", "skip": true}
        \\  ]
        \\}
    ;
    var recipe = try parseRecipeJson(t.allocator, recipe_json);
    defer recipe.deinit();
    try t.expectEqual(@as(usize, 5), recipe.rules.len);

    const base_rate: format.Rate = .{ .n = 64 };
    const base_dec = try resolveDecodeSpec(base_rate, .spec1, "", null);
    const cli_rules = [_]Rule{
        try parseRuleSpec("layers.1.experts.up_proj=2.5:pair1"),
        try parseRuleSpec("layers.0.self_attn.q_proj.weight=skip"),
    };

    const opts: Options = .{ .rate = base_rate, .dec = base_dec, .rules = &cli_rules };
    const up2 = (try resolveTensorSpec("layers.2.experts.up_proj", &opts, recipe.rules)).?;
    try t.expectEqual(@as(u32, 48), up2.rate.n);
    try t.expectEqual(format.Codebook.pair1, up2.dec.codebook);
    try t.expectEqual(format.Window.w18, up2.dec.window.effectiveForRate(up2.rate));

    // CLI override wins over recipe's layer-1 override.
    const up1 = (try resolveTensorSpec("layers.1.experts.up_proj", &opts, recipe.rules)).?;
    try t.expectEqual(@as(u32, 40), up1.rate.n);
    try t.expectEqual(format.Codebook.pair1, up1.dec.codebook);

    // Window override on spec1 selects spec1-w15 automatically.
    const attn1 = (try resolveTensorSpec("layers.1.self_attn.q_proj.weight", &opts, recipe.rules)).?;
    try t.expectEqual(@as(u32, 80), attn1.rate.n);
    try t.expectEqual(format.Codebook.spec1, attn1.dec.codebook);
    try t.expectEqual(format.Window.w15, attn1.dec.window);
    try t.expectEqualStrings("spec1-w15", codebook_tables.tables[attn1.dec.table.?].name);

    // Skip rules from both recipe and CLI return null.
    try t.expect((try resolveTensorSpec("layers.0.gate_kernel", &opts, recipe.rules)) == null);
    try t.expect((try resolveTensorSpec("layers.0.self_attn.q_proj.weight", &opts, recipe.rules)) == null);

    // Unmatched tensor keeps base rate/codebook.
    const other = (try resolveTensorSpec("layers.0.mlp.down_proj.weight", &opts, recipe.rules)).?;
    try t.expectEqual(@as(u32, 64), other.rate.n);
    try t.expectEqual(format.Codebook.spec1, other.dec.codebook);

    // Malformed recipes are rejected.
    const bad_recipes = [_][]const u8{
        "{}",
        "{\"rules\":{}}",
        "{\"rules\":[{\"match\":\"*\"}]}",
        "{\"rules\":[{\"match\":\"*\",\"skip\":true,\"k\":4}]}",
        "{\"rules\":[{\"match\":\"*\",\"bits\":4}]}",
        "{\"rules\":[{\"match\":\"\",\"k\":4}]}",
        "{\"rules\":[{\"match\":\"*\",\"k\":4,\"window\":99}]}",
    };
    for (bad_recipes) |txt| try expectError(error.BadStqRecipe, parseRecipeJson(t.allocator, txt));

    // Incompatible rate/codebook combinations fail eagerly during resolution.
    const pair1_base = try resolveDecodeSpec(.{ .n = 48 }, .pair1, "", null);
    try expectError(error.Pair1RateUnsupported, resolveRuleSpec(try parseRuleSpec("*=6"), .{ .n = 48 }, pair1_base));
    const ok_override = try resolveRuleSpec(try parseRuleSpec("*=6:spec1"), .{ .n = 48 }, pair1_base);
    try t.expectEqual(format.Codebook.spec1, ok_override.dec.codebook);
    try t.expectEqual(@as(u32, 96), ok_override.rate.n);

    // Direct resolveDecodeSpec callers cannot bypass the 12..16 window floor or select retired codebooks.
    try expectError(error.CodebookUnsupported, resolveDecodeSpec(.{ .n = 64 }, .mcg, "", .w15));
    try expectError(error.CodebookUnsupported, resolveDecodeSpec(.{ .n = 64 }, .mul1, "", .w15));
    try expectError(error.CodebookUnsupported, resolveDecodeSpec(.{ .n = 64 }, .std1, "", .w15));
    try expectError(error.WindowUnsupported, resolveDecodeSpec(.{ .n = 64 }, .spec1, "", .w11));
    for ([_][]const u8{ "mcg", "mul1", "std1", "exl3-mcg", "exl3-mul1", "stq-std1" }) |retired| {
        try t.expect(parseCodebookName(retired) == null);
    }
    try t.expectEqual(format.Codebook.pair1, parseCodebookName("pair1").?);
    try t.expectEqual(format.Codebook.pair1, parseCodebookName("stq-pair1").?);
    try t.expectEqual(format.Codebook.spec1, parseCodebookName("spec1").?);
    try t.expectEqual(format.Codebook.spec1, parseCodebookName("stq-spec1").?);
}

test "stq_tensor: findHessianEntry and findSliceHessianEntry return arena-backed TensorEntry.name" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_abs = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const h_file = try std.fmt.allocPrint(t.allocator, "{s}/hessians.safetensors", .{tmp_abs});
    defer t.allocator.free(h_file);

    const payload: [16]u8 = @splat(0);
    const keys = [_][]const u8{
        "exact_h",
        "stacked_h.H",
        "stripped_plain",
        "stripped_dot.H",
        "sl_dot.0",
        "sl_dot_h.1.H",
        "sl_brk[2]",
        "sl_brk_h[3].H",
        "w_dot.0",
        "w_dot_h.1.H",
        "w_brk[2]",
        "w_brk_h[3].H",
    };
    {
        var hw = StqShardWriter.init(t.allocator, "hessians.safetensors", false);
        defer hw.deinit();
        for (keys) |k| try hw.add(k, "F32", &.{ 2, 2 }, &payload, false);
        try hw.flush(io, tmp.dir, "hessians.safetensors", &.{});
    }

    var hf = try OpenedFile.open(t.allocator, h_file);
    defer hf.close();

    const clobberStack = struct {
        fn call() void {
            var junk: [1024]u8 = @splat(0xAA);
            std.mem.doNotOptimizeAway(&junk);
        }
    }.call;

    const whole_cases = [_][2][]const u8{
        .{ "exact_h", "exact_h" },
        .{ "stacked_h", "stacked_h.H" },
        .{ "stripped_plain.weight", "stripped_plain" },
        .{ "stripped_dot.weight", "stripped_dot.H" },
    };
    for (whole_cases) |c| {
        const en = (try findHessianEntry(&hf, c[0])).?;
        @call(.never_inline, clobberStack, .{});
        try t.expectEqualStrings(c[1], en.name);
        try t.expectEqual(hf.root.getEntry(c[1]).?.key_ptr.*.ptr, en.name.ptr);
    }

    const slice_cases = [_]struct { tensor: []const u8, sl: usize, expected: []const u8 }{
        .{ .tensor = "sl_dot", .sl = 0, .expected = "sl_dot.0" },
        .{ .tensor = "sl_dot_h", .sl = 1, .expected = "sl_dot_h.1.H" },
        .{ .tensor = "sl_brk", .sl = 2, .expected = "sl_brk[2]" },
        .{ .tensor = "sl_brk_h", .sl = 3, .expected = "sl_brk_h[3].H" },
        .{ .tensor = "w_dot.weight", .sl = 0, .expected = "w_dot.0" },
        .{ .tensor = "w_dot_h.weight", .sl = 1, .expected = "w_dot_h.1.H" },
        .{ .tensor = "w_brk.weight", .sl = 2, .expected = "w_brk[2]" },
        .{ .tensor = "w_brk_h.weight", .sl = 3, .expected = "w_brk_h[3].H" },
    };
    for (slice_cases) |c| {
        const en = (try findSliceHessianEntry(&hf, c.tensor, c.sl)).?;
        @call(.never_inline, clobberStack, .{});
        try t.expectEqualStrings(c.expected, en.name);
        try t.expectEqual(hf.root.getEntry(c.expected).?.key_ptr.*.ptr, en.name.ptr);
    }
}

test "stq_tensor: isStqCompanionTensor protects 3D STQ scale arrays from double-quantization" {
    const t = std.testing;
    const opts = Options{ .min_numel = 1024 };
    const suh_3d = TensorEntry{
        .name = "layers.1.experts.up_proj.suh",
        .dtype = "F16",
        .shape = .{ 256, 8192, 0, 0, 0, 0, 0, 0 },
        .rank = 2,
    };
    try t.expect(isStqCompanionTensor(suh_3d.name));
    try t.expect(!shouldQuantize(suh_3d.name, suh_3d, opts));
    try t.expect(isStqCompanionTensor("x.svh"));
    try t.expect(isStqCompanionTensor("x.trellis"));
    try t.expect(isStqCompanionTensor("x.trellis_pm"));
    try t.expect(!isStqCompanionTensor("layers.1.experts.up_proj"));
}

test "stq_tensor: mixed-precision recipe, 3D stacked/per-slice/shared Hessians, and sharded --hessians dir round-trip" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_abs = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var prng = std.Random.DefaultPrng.init(0x57C05678);
    const rnd = prng.random();

    const makeBf16 = struct {
        fn call(alloc: std.mem.Allocator, r: std.Random, count: usize, scale: f32) ![]u8 {
            const vals = try alloc.alloc(f32, count);
            defer alloc.free(vals);
            for (vals) |*v| v.* = r.floatNorm(f32) * scale;
            return encodeF32ToDtype(alloc, .bf16, vals);
        }
    }.call;

    const makeDiagH = struct {
        fn call(alloc: std.mem.Allocator, n: usize, bias: f32) ![]f32 {
            const h = try alloc.alloc(f32, n * n);
            @memset(h, 0);
            for (0..n) |i| h[i * n + i] = bias + @as(f32, @floatFromInt(i % 8)) * 0.125;
            return h;
        }
    }.call;

    // Input sharded directory with 2 shards:
    //  layer-001.safetensors: 2D attn [128,128], 3D stacked experts up_proj [2,128,128], 3D per-slice down_proj [2,128,128], router [128,128] (skipped)
    //  layer-002.safetensors: 3D shared-H experts up_proj [2,128,128], 2D lm_head [128,128]
    try tmp.dir.createDirPath(io, "in_shards");
    try tmp.dir.createDirPath(io, "h_shards");
    var in_dir = try tmp.dir.openDir(io, "in_shards", .{});
    defer in_dir.close(io);
    var h_dir = try tmp.dir.openDir(io, "h_shards", .{});
    defer h_dir.close(io);

    const w_attn = try makeBf16(t.allocator, rnd, 128 * 128, 0.04);
    defer t.allocator.free(w_attn);
    const w_up1 = try makeBf16(t.allocator, rnd, 2 * 128 * 128, 0.05);
    defer t.allocator.free(w_up1);
    const w_dn1 = try makeBf16(t.allocator, rnd, 2 * 128 * 128, 0.05);
    defer t.allocator.free(w_dn1);
    const w_router = try makeBf16(t.allocator, rnd, 128 * 128, 0.03);
    defer t.allocator.free(w_router);
    const w_up2 = try makeBf16(t.allocator, rnd, 2 * 128 * 128, 0.05);
    defer t.allocator.free(w_up2);
    const w_head = try makeBf16(t.allocator, rnd, 128 * 128, 0.04);
    defer t.allocator.free(w_head);

    {
        var sw = StqShardWriter.init(t.allocator, "layer-001.safetensors", false);
        defer sw.deinit();
        try sw.add("layers.1.self_attn.q_proj.weight", "BF16", &.{ 128, 128 }, w_attn, false);
        try sw.add("layers.1.experts.up_proj", "BF16", &.{ 2, 128, 128 }, w_up1, false);
        try sw.add("layers.1.experts.down_proj", "BF16", &.{ 2, 128, 128 }, w_dn1, false);
        try sw.add("layers.1.router.weight", "BF16", &.{ 128, 128 }, w_router, false);
        try sw.flush(io, in_dir, "layer-001.safetensors", &.{});
    }
    {
        var sw = StqShardWriter.init(t.allocator, "layer-002.safetensors", false);
        defer sw.deinit();
        try sw.add("layers.2.experts.up_proj", "BF16", &.{ 2, 128, 128 }, w_up2, false);
        try sw.add("lm_head.weight", "BF16", &.{ 128, 128 }, w_head, false);
        try sw.flush(io, in_dir, "layer-002.safetensors", &.{});
    }

    // Per-shard Hessians:
    //  h_shards/layer-001.safetensors: stacked 3D [2,128,128] for up_proj, per-slice 2D `.0.H`/`.1.H` for down_proj
    //  h_shards/layer-002.safetensors: shared 2D [128,128] for layers.2.experts.up_proj
    const h0 = try makeDiagH(t.allocator, 128, 1.0);
    defer t.allocator.free(h0);
    const h1 = try makeDiagH(t.allocator, 128, 2.0);
    defer t.allocator.free(h1);
    const h_stack = try t.allocator.alloc(f32, 2 * 128 * 128);
    defer t.allocator.free(h_stack);
    @memcpy(h_stack[0 .. 128 * 128], h0);
    @memcpy(h_stack[128 * 128 ..], h1);

    {
        var hw = StqShardWriter.init(t.allocator, "layer-001.safetensors", false);
        defer hw.deinit();
        try hw.add("layers.1.experts.up_proj.H", "F32", &.{ 2, 128, 128 }, std.mem.sliceAsBytes(h_stack), false);
        try hw.add("layers.1.experts.down_proj.0.H", "F32", &.{ 128, 128 }, std.mem.sliceAsBytes(h0), false);
        try hw.add("layers.1.experts.down_proj.1.H", "F32", &.{ 128, 128 }, std.mem.sliceAsBytes(h1), false);
        try hw.flush(io, h_dir, "layer-001.safetensors", &.{});
    }
    {
        var hw = StqShardWriter.init(t.allocator, "layer-002.safetensors", false);
        defer hw.deinit();
        try hw.add("layers.2.experts.up_proj.H", "F32", &.{ 128, 128 }, std.mem.sliceAsBytes(h0), false);
        try hw.flush(io, h_dir, "layer-002.safetensors", &.{});
    }

    // Write JSON recipe mixing spec1 K5/K6, pair1 K2/K3, and skip.
    const recipe_text =
        \\{
        \\  "rules": [
        \\    {"match": "*self_attn*", "k": 5, "codebook": "spec1"},
        \\    {"match": "layers.*.experts.up_proj", "k": 2, "codebook": "pair1"},
        \\    {"match": "layers.*.experts.down_proj", "k": 3, "codebook": "pair1"},
        \\    {"match": "*lm_head*", "k": 6, "codebook": "spec1"},
        \\    {"match": "*router*", "skip": true}
        \\  ]
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "recipe.json", .data = recipe_text });

    const in_path = try std.fmt.allocPrint(t.allocator, "{s}/in_shards", .{tmp_abs});
    defer t.allocator.free(in_path);
    const h_path = try std.fmt.allocPrint(t.allocator, "{s}/h_shards", .{tmp_abs});
    defer t.allocator.free(h_path);
    const recipe_path = try std.fmt.allocPrint(t.allocator, "{s}/recipe.json", .{tmp_abs});
    defer t.allocator.free(recipe_path);
    const out_path = try std.fmt.allocPrint(t.allocator, "{s}/out_stq", .{tmp_abs});
    defer t.allocator.free(out_path);
    const dq_path = try std.fmt.allocPrint(t.allocator, "{s}/out_dq", .{tmp_abs});
    defer t.allocator.free(dq_path);

    const spec1_tid = codebook_tables.indexOf("spec1-w16");
    const qsum = try run(t.allocator, io, .{
        .mode = .quantize,
        .in_path = in_path,
        .out_path = out_path,
        .hessians_path = h_path,
        .recipe_path = recipe_path,
        .rate = .{ .n = 64 },
        .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_tid },
        .tile_order = .pair_major,
        .pin_pass = 64,
        .min_numel = 1024,
    }, null, null);

    // 5 quantized tensors (attn, up1, dn1, up2, lm_head), 1 skipped router; 3 of 5 used 3D Hessians.
    try t.expectEqual(@as(usize, 2), qsum.shards);
    try t.expectEqual(@as(usize, 5), qsum.quantized);
    try t.expectEqual(@as(usize, 1), qsum.passthrough);
    try t.expectEqual(@as(usize, 3), qsum.hessian_used);

    // Verify mixed metadata on layer-001 (spec1 K5 + pair1 K2/K3).
    const out_l1 = try std.fmt.allocPrint(t.allocator, "{s}/layer-001.safetensors", .{out_path});
    defer t.allocator.free(out_l1);
    {
        var opened = try OpenedFile.open(t.allocator, out_l1);
        defer opened.close();
        try t.expectEqualStrings("mixed", opened.metadataString("codebook").?);
        try t.expectEqualStrings("5", opened.metadataString("k").?);
        try t.expect(opened.root.get("layers.1.router.weight") != null);
        try t.expect(opened.root.get("layers.1.router.weight.trellis_pm") == null);
    }

    // Verify round-trip NMSE and dequantize across both mixed-precision shards.
    const vsum = try run(t.allocator, io, .{
        .mode = .verify,
        .in_path = in_path,
        .stq_path = out_path,
    }, null, null);
    try t.expectEqual(@as(usize, 5), vsum.quantized);
    try t.expect(std.math.isFinite(vsum.weighted_nmse) and vsum.weighted_nmse < 0.08);

    const dsum = try run(t.allocator, io, .{
        .mode = .dequantize,
        .in_path = out_path,
        .out_path = dq_path,
        .out_dtype = .bf16,
    }, null, null);
    try t.expectEqual(@as(usize, 5), dsum.quantized);
    try t.expectEqual(@as(usize, 1), dsum.passthrough);

    // Mismatched stacked 3D Hessian shape must return error.HessianShapeMismatch.
    const bad_h_path = try std.fmt.allocPrint(t.allocator, "{s}/bad_h.safetensors", .{tmp_abs});
    defer t.allocator.free(bad_h_path);
    const bad_out_path = try std.fmt.allocPrint(t.allocator, "{s}/bad_out.safetensors", .{tmp_abs});
    defer t.allocator.free(bad_out_path);
    {
        var hw = StqShardWriter.init(t.allocator, "bad_h.safetensors", false);
        defer hw.deinit();
        try hw.add("layers.1.experts.up_proj.H", "F32", &.{ 3, 128, 128 }, std.mem.sliceAsBytes(h_stack), false);
        try hw.flush(io, tmp.dir, "bad_h.safetensors", &.{});
    }
    const in_l1 = try std.fmt.allocPrint(t.allocator, "{s}/layer-001.safetensors", .{in_path});
    defer t.allocator.free(in_l1);
    try expectError(error.HessianShapeMismatch, run(t.allocator, io, .{
        .mode = .quantize,
        .in_path = in_l1,
        .out_path = bad_out_path,
        .hessians_path = bad_h_path,
        .rate = .{ .n = 64 },
        .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_tid },
        .min_numel = 1024,
    }, null, null));
}

test "stq_tensor: readBytesReported names failing tensor and byte size through report callback" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const header = "{\"big.experts.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    var raw: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, raw[0..8], header.len, .little);
    @memcpy(raw[8..][0..header.len], header);
    @memset(raw[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "trunc.safetensors", .data = &raw });

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(tmp_abs);
    const in_path = try std.fmt.allocPrint(t.allocator, "{s}/trunc.safetensors", .{tmp_abs});
    defer t.allocator.free(in_path);

    var opened = try OpenedFile.open(t.allocator, in_path);
    defer opened.close();
    const entries = try opened.collectEntries(t.allocator);
    defer t.allocator.free(entries);

    const Capture = struct {
        buf: [256]u8 = undefined,
        len: usize = 0,
        fn cb(ctx: ?*anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const n = @min(line.len, self.buf.len);
            @memcpy(self.buf[0..n], line[0..n]);
            self.len = n;
        }
    };
    var cap = Capture{};
    try expectError(error.TruncatedSafetensors, opened.readBytesReported(t.allocator, entries[0], Capture.cb, &cap));
    const msg = cap.buf[0..cap.len];
    try t.expect(std.mem.indexOf(u8, msg, "big.experts.weight") != null);
    try t.expect(std.mem.indexOf(u8, msg, "16 bytes") != null);
    try t.expect(std.mem.indexOf(u8, msg, "TruncatedSafetensors") != null);
}

test "stq_tensor: StqShardWriter.flush removes its .tmp file when publishing fails" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // A non-empty directory squatting on the destination name makes the final rename fail
    // after the temp shard is fully written; the errdefer must still remove `.<name>.tmp`.
    try tmp.dir.createDirPath(io, "out.safetensors/occupied");

    var writer = StqShardWriter.init(t.allocator, "out.safetensors", false);
    defer writer.deinit();
    const bytes = [_]u8{ 1, 2, 3, 4 };
    try writer.add("w", "U8", &.{4}, &bytes, false);
    try t.expect(std.meta.isError(writer.flush(io, tmp.dir, "out.safetensors", &.{})));

    var it = tmp.dir.iterate();
    while (try it.next(io)) |entry| {
        try t.expect(!std.mem.endsWith(u8, entry.name, ".tmp"));
    }
}

test "stq_tensor: collectSafetensorsInDir accepts symlinked shards and skips dangling links" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.createDirPath(io, "snap");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/a", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "snap/model-2.safetensors", .data = "y" });
    try tmp.dir.symLink(io, "../blobs/a", "snap/model-1.safetensors", .{});
    try tmp.dir.symLink(io, "../blobs/missing", "snap/dangling.safetensors", .{});
    try tmp.dir.symLink(io, "../blobs", "snap/dir.safetensors", .{});

    var snap = try tmp.dir.openDir(io, "snap", .{ .iterate = true });
    defer snap.close(io);
    const files = try collectSafetensorsInDir(t.allocator, io, snap);
    defer {
        for (files) |f| t.allocator.free(f);
        t.allocator.free(files);
    }
    try t.expectEqual(@as(usize, 2), files.len);
    try t.expectEqualStrings("model-1.safetensors", files[0]);
    try t.expectEqualStrings("model-2.safetensors", files[1]);
}

test "stq_tensor: vectorized dtype conversions and blocked transpose match scalar across edge shapes and specials" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x570_731);
    const rnd = prng.random();

    const specials = [_]f32{
        0.0,               -0.0,               1e-7,              -1e-7,
        1.0,               -1.0,               65504.0,           -65504.0,
        std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), 0.12345679,
    };

    // 1. decodeFloatToF32 (F16, F64) and encodeF32ToDtype (bf16, f16) over empty, sub-vector, exact, and odd lengths.
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 2055 }) |len| {
        const f32_src = try t.allocator.alloc(f32, len);
        defer t.allocator.free(f32_src);
        for (f32_src, 0..) |*v, i| v.* = if (i < specials.len) specials[i] else rnd.floatNorm(f32) * 50.0;

        // encodeF32ToDtype (.bf16 and .f16)
        const bf_bytes = try encodeF32ToDtype(t.allocator, .bf16, f32_src);
        defer t.allocator.free(bf_bytes);
        try t.expectEqual(len * 2, bf_bytes.len);
        for (f32_src, 0..) |v, i| {
            const want_bits = pack.bf16FromF32(v);
            const got_bits = std.mem.readInt(u16, bf_bytes[i * 2 ..][0..2], .little);
            if (std.math.isNan(v)) {
                try t.expect((got_bits & 0x7F80) == 0x7F80 and (got_bits & 0x007F) != 0);
            } else {
                try t.expectEqual(want_bits, got_bits);
            }
        }

        const f16_bytes = try encodeF32ToDtype(t.allocator, .f16, f32_src);
        defer t.allocator.free(f16_bytes);
        try t.expectEqual(len * 2, f16_bytes.len);
        for (f32_src, 0..) |v, i| {
            const want_bits = format.f32ToF16Bits(v);
            const got_bits = std.mem.readInt(u16, f16_bytes[i * 2 ..][0..2], .little);
            if (std.math.isNan(v)) {
                try t.expect(std.math.isNan(format.f16BitsToF32(got_bits)));
            } else {
                try t.expectEqual(want_bits, got_bits);
            }
        }

        // decodeFloatToF32 ("F16")
        const raw_f16 = try t.allocator.alignedAlloc(u8, .of(u64), len * 2);
        defer t.allocator.free(raw_f16);
        @memcpy(raw_f16, f16_bytes);
        const f16_dec = try t.allocator.alloc(f32, len);
        defer t.allocator.free(f16_dec);
        try decodeFloatToF32("F16", raw_f16, f16_dec);
        for (0..len) |i| {
            const bits = std.mem.readInt(u16, f16_bytes[i * 2 ..][0..2], .little);
            const want = format.f16BitsToF32(bits);
            if (std.math.isNan(want)) {
                try t.expect(std.math.isNan(f16_dec[i]));
            } else {
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(f16_dec[i])));
            }
        }

        // decodeFloatToF32 ("F64")
        const raw_f64 = try t.allocator.alignedAlloc(u8, .of(u64), len * 8);
        defer t.allocator.free(raw_f64);
        const f64_slice = std.mem.bytesAsSlice(f64, raw_f64);
        for (f64_slice, 0..) |*v, i| v.* = if (i < specials.len) @as(f64, specials[i]) else rnd.floatNorm(f64) * 1e4;
        const f64_dec = try t.allocator.alloc(f32, len);
        defer t.allocator.free(f64_dec);
        try decodeFloatToF32("F64", raw_f64, f64_dec);
        for (f64_slice, f64_dec) |v, got| {
            const want: f32 = @floatCast(v);
            if (std.math.isNan(want)) {
                try t.expect(std.math.isNan(got));
            } else {
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
    }

    // 2. loadPaddedMatrix & unpadMatrix (transpose = true) over empty, sub-4, exact, odd, and >32 shapes.
    const shapes = [_][4]usize{
        .{ 0, 0, 0, 0 },
        .{ 1, 1, 4, 4 },
        .{ 3, 5, 8, 8 },
        .{ 4, 4, 4, 4 },
        .{ 7, 11, 16, 16 },
        .{ 31, 33, 64, 64 },
        .{ 32, 32, 32, 32 },
        .{ 37, 69, 128, 128 },
    };
    for (shapes) |sh| {
        const orig_in = sh[0];
        const orig_out = sh[1];
        const pad_in = sh[2];
        const pad_out = sh[3];
        const src = try t.allocator.alloc(f32, orig_out * orig_in);
        defer t.allocator.free(src);
        for (src, 0..) |*v, i| v.* = if (i < specials.len) specials[i] else rnd.floatNorm(f32);

        const got_pad = try t.allocator.alloc(f32, pad_in * pad_out);
        defer t.allocator.free(got_pad);
        loadPaddedMatrix(got_pad, src, orig_in, orig_out, pad_in, pad_out, true);

        const want_pad = try t.allocator.alloc(f32, pad_in * pad_out);
        defer t.allocator.free(want_pad);
        @memset(want_pad, 0);
        for (0..orig_out) |o| for (0..orig_in) |i| {
            want_pad[i * pad_out + o] = src[o * orig_in + i];
        };
        for (want_pad, got_pad) |w_v, g_v| {
            if (std.math.isNan(w_v)) {
                try t.expect(std.math.isNan(g_v));
            } else {
                try t.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
            }
        }

        const got_unpad = try t.allocator.alloc(f32, orig_out * orig_in);
        defer t.allocator.free(got_unpad);
        unpadMatrix(got_unpad, got_pad, orig_in, orig_out, pad_in, pad_out, true);
        for (src, got_unpad) |w_v, g_v| {
            if (std.math.isNan(w_v)) {
                try t.expect(std.math.isNan(g_v));
            } else {
                try t.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
            }
        }
    }
}

test "stq_tensor: dequant/verify refuses pair1 with window != 16 even without table key, and refuses retired std1/mcg/mul1" {
    const t = std.testing;
    const io = t.io;

    // 1. Direct StqTensorMeta.decodeSpec: pair1 without "table" and window != 16 must be refused,
    //    never silently mask 16-bit PAIR1 codewords down to 12/15/8 bits!
    const bad_pair1_cases = [_][]const u8{
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":32,"codebook":"pair1","window":15,"tile_order":"pack","transposed":true}
        ,
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":32,"codebook":"pair1","window":12,"tile_order":"pack","transposed":true}
        ,
        \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":32,"codebook":"pair1","window":8,"tile_order":"pack","transposed":true}
        ,
    };
    for (bad_pair1_cases) |json_txt| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json_txt, .{});
        defer parsed.deinit();
        const meta = try StqTensorMeta.parse(parsed.value);
        try expectError(error.Pair1WindowNot16, meta.decodeSpec(.{}));
    }

    // 1b. Retired std1 at n=96 (outside std1 table range) still refuses as CodebookUnsupported first.
    {
        const json_txt =
            \\{"orig_shape":[128,128],"padded_in":128,"padded_out":128,"n":96,"codebook":"std1","table":"std1","window":15,"tile_order":"pack","transposed":true}
        ;
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json_txt, .{});
        defer parsed.deinit();
        const meta = try StqTensorMeta.parse(parsed.value);
        try expectError(error.CodebookUnsupported, meta.decodeSpec(.{}));
    }

    // 2. End-to-end bento dequant on an existing retired std1 / mcg / mul1 STQ file refuses cleanly with CodebookUnsupported.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_path = tmp_buf[0..try tmp.dir.realPath(io, &tmp_buf)];

    const retired_metas = [_]struct { fname: []const u8, meta: []const u8 }{
        .{ .fname = "retired_std1.safetensors", .meta = "{\"w\":{\"orig_shape\":[128,128],\"padded_in\":128,\"padded_out\":128,\"n\":32,\"codebook\":\"std1\",\"table\":\"std1\",\"window\":15,\"tile_order\":\"pack\",\"transposed\":true}}" },
        .{ .fname = "retired_mcg.safetensors", .meta = "{\"w\":{\"orig_shape\":[128,128],\"padded_in\":128,\"padded_out\":128,\"n\":32,\"codebook\":\"mcg\",\"window\":15,\"tile_order\":\"pack\",\"transposed\":true}}" },
        .{ .fname = "retired_mul1.safetensors", .meta = "{\"w\":{\"orig_shape\":[128,128],\"padded_in\":128,\"padded_out\":128,\"n\":32,\"codebook\":\"mul1\",\"window\":15,\"tile_order\":\"pack\",\"transposed\":true}}" },
    };
    const trellis_zero = try t.allocator.alloc(u16, 8 * 8 * 32);
    defer t.allocator.free(trellis_zero);
    @memset(trellis_zero, 0);
    const scale_one = try t.allocator.alloc(u16, 128);
    defer t.allocator.free(scale_one);
    @memset(scale_one, format.f32ToF16Bits(1.0));

    for (retired_metas) |rm| {
        var wr = StqShardWriter.init(t.allocator, rm.fname, false);
        defer wr.deinit();
        try wr.add("w.trellis", "U16", &.{ 8, 8, 32 }, std.mem.sliceAsBytes(trellis_zero), false);
        try wr.add("w.suh", "F16", &.{128}, std.mem.sliceAsBytes(scale_one), false);
        try wr.add("w.svh", "F16", &.{128}, std.mem.sliceAsBytes(scale_one), false);
        try wr.flush(io, tmp.dir, rm.fname, &.{
            .{ "format", "stq" },
            .{ "stq_tensors", rm.meta },
        });
        const in_path = try std.fmt.allocPrint(t.allocator, "{s}/{s}", .{ tmp_path, rm.fname });
        defer t.allocator.free(in_path);
        const out_path = try std.fmt.allocPrint(t.allocator, "{s}/out_{s}", .{ tmp_path, rm.fname });
        defer t.allocator.free(out_path);
        try expectError(error.CodebookUnsupported, run(t.allocator, io, .{
            .mode = .dequantize,
            .in_path = in_path,
            .out_path = out_path,
        }, null, null));
    }

    // 3. End-to-end bento dequant on a corrupt PAIR1 STQ file with window=12 and omitted "table"
    //    must refuse instead of silently writing corrupted weights.
    {
        var wr = StqShardWriter.init(t.allocator, "corrupt_pair1_w12.safetensors", false);
        defer wr.deinit();
        try wr.add("w.trellis", "U16", &.{ 8, 8, 32 }, std.mem.sliceAsBytes(trellis_zero), false);
        try wr.add("w.suh", "F16", &.{128}, std.mem.sliceAsBytes(scale_one), false);
        try wr.add("w.svh", "F16", &.{128}, std.mem.sliceAsBytes(scale_one), false);
        try wr.flush(io, tmp.dir, "corrupt_pair1_w12.safetensors", &.{
            .{ "format", "stq" },
            .{ "stq_tensors", "{\"w\":{\"orig_shape\":[128,128],\"padded_in\":128,\"padded_out\":128,\"n\":32,\"codebook\":\"pair1\",\"window\":12,\"tile_order\":\"pack\",\"transposed\":true}}" },
        });
        const in_path = try std.fmt.allocPrint(t.allocator, "{s}/corrupt_pair1_w12.safetensors", .{tmp_path});
        defer t.allocator.free(in_path);
        const out_path = try std.fmt.allocPrint(t.allocator, "{s}/out_corrupt_pair1_w12.safetensors", .{tmp_path});
        defer t.allocator.free(out_path);
        try expectError(error.Pair1WindowNot16, run(t.allocator, io, .{
            .mode = .dequantize,
            .in_path = in_path,
            .out_path = out_path,
        }, null, null));
    }
}

test "pair1 window rules preserve mixed policy with explicit table" {
    const t = std.testing;
    var recipe = try parseRecipeJson(t.allocator,
        \\{"rules":[{"match":"gate","k":1.75,"codebook":"pair1","window":"16+18"},{"match":"down","k":3,"codebook_table":"pair1-w16-v1"}]}
    );
    defer recipe.deinit();
    const gate = try resolveRuleSpec(recipe.rules[0], .{ .n = 48 }, .{ .codebook = .spec1 });
    const down = try resolveRuleSpec(recipe.rules[1], gate.rate, gate.dec);
    try t.expectEqual(format.Window.w16, gate.dec.window.effectiveForRate(gate.rate));
    try t.expectEqual(format.Window.w18, down.dec.window.effectiveForRate(down.rate));
}

test "stq_tensor: CabiSink adapter/bridge uses callconv(.c) and round-trips report lines" {
    const t = std.testing;
    const sink_mod = @import("../core/sink.zig");
    comptime {
        const write_fn = @typeInfo(@typeInfo(@FieldType(sink_mod.CabiSink, "write")).pointer.child).@"fn";
        try t.expectEqual(std.builtin.CallingConvention.c, write_fn.attrs.@"callconv");
    }
    const Rec = struct {
        buf: [64]u8 = undefined,
        len: usize = 0,
        fn write(ctx: ?*anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            @memcpy(self.buf[0..line.len], line);
            self.len = line.len;
        }
    };
    var rec = Rec{};
    var adapter = sink_mod.Adapter{};
    const cabi = adapter.bind(.{ .ctx = &rec, .write = Rec.write });
    var bridge = sink_mod.Bridge{};
    const local = bridge.bind(cabi).?;
    local.write(local.ctx, "quantized 16 tensors");
    try t.expectEqualStrings("quantized 16 tensors", rec.buf[0..rec.len]);
}

test "stq_tensor: pair1-v2 verifies standalone and mixed table stamps and preserves implicit v1 reads" {
    const t = std.testing;
    const rate = format.Rate{ .n = 24 };
    var meta = StqTensorMeta{ .codebook = .pair1, .n = rate.n };
    try t.expectEqual(format.pair1Pair(rate), (try meta.decodeSpec(.{})).pairForRate(rate));
    meta.table_name = "pair1-v2";
    try expectError(error.TrellisCodebookTableDigestMismatch, meta.decodeSpec(.{}));
    try t.expect((try meta.decodeSpec(.{ .table = "pair1-v2", .digest = "8ce0c41f" })).isPair1V2());
    meta.digest = "8ce0c41f";
    try t.expect((try meta.decodeSpec(.{})).isPair1V2());
    try expectError(error.TrellisCodebookTableDigestMismatch, meta.decodeSpec(.{ .table = "pair1-v2", .digest = "c089b4eb" }));
    try expectError(error.CodebookTableMismatch, meta.decodeSpec(.{ .table = "pair1-w16-v1", .digest = "c089b4eb" }));
    meta.digest = "deadbeef";
    try expectError(error.TrellisCodebookTableDigestMismatch, meta.decodeSpec(.{ .table = "pair1-v2", .digest = "8ce0c41f" }));
    meta.digest = "8ce0c41f";
    meta.n = 48;
    try expectError(error.TrellisCodebookTableRateMissing, meta.decodeSpec(.{}));
    meta.window = .w18;
    try t.expect((try meta.decodeSpec(.{ .codebook = "mixed" })).isPair1V2());
    try t.expect((try meta.decodeSpec(.{ .window = "16+18" })).isPair1V2());
    try expectError(error.CodebookTableMismatch, meta.decodeSpec(.{ .codebook = "spec1" }));
    try expectError(error.TrellisCodebookTableWindowMismatch, meta.decodeSpec(.{ .window = "16" }));
    meta.n = 44;
    try expectError(error.TrellisCodebookTableWindowMismatch, meta.decodeSpec(.{ .window = "16+18" }));
}

test "stq_tensor: pair1-w18-v3 requires its own stamp and a fixed W18" {
    const t = std.testing;
    const v3 = codebook_tables.lookup("pair1-w18-v3").?;
    var meta = StqTensorMeta{ .codebook = .pair1, .n = 32, .window = .w18, .table_name = v3.name };
    try expectError(error.TrellisCodebookTableDigestMismatch, meta.decodeSpec(.{}));
    meta.digest = v3.digest;
    try t.expect((try meta.decodeSpec(.{ .codebook = "mixed" })).isPair1W18V3());
    try expectError(error.TrellisCodebookTableDigestMismatch, meta.decodeSpec(.{ .digest = "8ce0c41f" }));
    meta.n = 48;
    try expectError(error.TrellisCodebookTableWindowMismatch, meta.decodeSpec(.{ .window = "16+18" }));
    meta.table_name = "pair1-w16-v1";
    try expectError(error.CodebookTableMismatch, meta.decodeSpec(.{}));
}
