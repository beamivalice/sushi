//! EXL3 / STQ precompiled custom kernels catalog (`sushi.metallib`).
//!
//! Top-level runtime name resolver & build-time unit emitter aggregating the 7 EXL3 metallib units
//! across `metallib_trellis_common.zig`, `metallib_trellis_dense.zig`, `metallib_trellis_moe.zig`, and
//! `metallib_trellis_rg.zig`.
const std = @import("std");
const custom = @import("metallib_custom.zig");
const common = @import("metallib_trellis_common.zig");
const dense = @import("metallib_trellis_dense.zig");
const moe = @import("metallib_trellis_moe.zig");
const rg = @import("metallib_trellis_rg.zig");
const trellis_mod = @import("sushi_trellis");
const device = @import("sushi_device");
const format = trellis_mod.format;
const tables = trellis_mod.codebook_tables;
const Dtype = custom.Dtype;
const KernelSpec = custom.KernelSpec;
const RuntimeInput = custom.RuntimeInput;
const RuntimeTarg = custom.RuntimeTarg;
const Resolved = custom.Resolved;

pub const CodecMeta = struct {
    cb: format.Codebook = .mul1,
    win: format.Window = .w16,
    digest: ?[]const u8 = null,
    fold_out: bool = true,

    /// Builds typed `CodecMeta` directly from an `exl3.Decode` without formatting or parsing kernel names.
    pub fn fromDecode(dec: format.Decode, fold_out: bool) CodecMeta {
        return .{
            .cb = dec.codebook,
            .win = dec.window,
            .digest = if (dec.codebook.tabledHashMask())
                (if (dec.table) |ti| (if (ti < tables.tables.len) tables.tables[ti].digest else null) else null)
            else
                null,
            .fold_out = fold_out,
        };
    }
};

pub const ClassRateMasks = struct { g: u32, u: u32 };

/// Typed query for single-rate EXL3 kernels (`resolveSingleRateTyped`), bypassing string-name parsing.
pub const SingleRateQuery = struct {
    base: []const u8,
    codec: CodecMeta = .{},
};

/// Typed query for mixed-rate standalone EXL3 kernels (`resolveMixedRgTyped`).
pub const MixedRgQuery = struct {
    kind: []const u8,
    codec: CodecMeta = .{},
    group: u32 = 0,
    resident: bool = false,
    tile_major: bool = false,
    clamp_limit: i32 = 0,
    rate_masks: ClassRateMasks,
};

/// Part B SIMD/NAX mode for fused DSv41 EXL3 stages (`FusedFzQuery`).
pub const FzPartBMode = enum { lane, one, shared_rows, smat, snax };

/// Typed query for fused DSv41 EXL3 pair/down stages (`resolveFusedFzTyped`).
pub const FusedFzQuery = struct {
    is_down: bool,
    a_codec: CodecMeta = .{},
    b_codec: CodecMeta = .{},
    b_rate_n: u32,
    group: u32 = 0,
    resident: bool = false,
    tile_major: bool = false,
    b_mode: FzPartBMode = .lane,
    rate_masks: ClassRateMasks,
};

/// Typed query for Qwen4 folded EXL3 kernels (`resolveFoldTyped`).
pub const FoldQuery = struct {
    mixed: bool,
    kind: common.RgKind,
    a_codec: CodecMeta = .{},
    tile_major: bool = false,
    with_logit: bool = false,
    clamp_limit: i32 = 0,
    rate_masks: ClassRateMasks = .{ .g = 0, .u = 0 },
    has_tr: bool = false,
    tr_simd: bool = false,
    b_codec: CodecMeta = .{},
    b_rate_n: u32 = 0,
};

fn parseWindowBits(s: []const u8) ?format.Window {
    if (std.mem.eql(u8, s, "1618")) return .w16_18;
    if (s.len == 0) return null;
    const v = std.fmt.parseInt(u8, s, 10) catch return null;
    return switch (v) {
        8 => .w8,
        9 => .w9,
        10 => .w10,
        11 => .w11,
        12 => .w12,
        13 => .w13,
        14 => .w14,
        15 => .w15,
        16 => .w16,
        18 => .w18,
        else => null,
    };
}

fn parseCbName(s: []const u8) ?format.Codebook {
    if (std.mem.eql(u8, s, "mul1")) return .mul1;
    if (std.mem.eql(u8, s, "mcg")) return .mcg;
    if (std.mem.eql(u8, s, "alpha")) return .alpha;
    if (std.mem.eql(u8, s, "spec1")) return .spec1;
    if (std.mem.eql(u8, s, "std1")) return .std1;
    if (std.mem.eql(u8, s, "pair1")) return .pair1;
    return null;
}

fn isHex8(s: []const u8) bool {
    if (s.len != 8) return false;
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

fn cbKindInt(cb: format.Codebook) i32 {
    return switch (cb) {
        .mul1 => 0,
        .mcg => 1,
        .alpha, .spec1, .std1 => 2,
        .pair1 => 0,
    };
}

const HashMaskPair = struct { mult: u32, mask: u32 };

fn lookupSingleHashMask(meta: CodecMeta, n: u32) ?HashMaskPair {
    if ((meta.win == .w18 or meta.win == .w16_18) and meta.cb != .pair1) return null;
    if (meta.cb == .pair1 and meta.win == .w18 and n < 44) return null;
    switch (meta.cb) {
        .mul1, .mcg => return .{ .mult = 0, .mask = 0 },
        .pair1 => return if (format.pair1Pair(.{ .n = n }) != null) .{ .mult = 0, .mask = 0 } else null,
        .alpha => {
            const hm = format.Codebook.alpha.hashMask().?;
            return .{ .mult = hm.mult, .mask = hm.mask };
        },
        .spec1, .std1 => {
            const dig = meta.digest orelse return null;
            for (&tables.tables) |*tbl| {
                if (tbl.codebook == meta.cb and std.mem.eql(u8, tbl.digest, dig)) {
                    const row = tbl.row(.{ .n = n }) orelse return null;
                    return .{ .mult = row[0], .mask = row[1] };
                }
            }
            return null;
        },
    }
}

fn lookupMixedTableId(meta: CodecMeta) ?i32 {
    switch (meta.cb) {
        .mul1, .mcg, .pair1, .alpha => return 0,
        .spec1 => {
            const dig = meta.digest orelse return null;
            if (std.mem.eql(u8, dig, "37f72431")) return 1; // spec1-w15
            if (std.mem.eql(u8, dig, "a8acacfc")) return 2; // spec1-w16
            return null;
        },
        .std1 => {
            const dig = meta.digest orelse return null;
            if (std.mem.eql(u8, dig, "c5dba171")) return 3; // std1
            return null;
        },
    }
}

fn hasResidentArgs(targs: []const RuntimeTarg) bool {
    return common.findIntTarg(targs, "OT_STRIDE") != null and common.findIntTarg(targs, "OT_LO") != null;
}

fn hasResidentGemmArgs(targs: []const RuntimeTarg) bool {
    return common.findIntTarg(targs, "IT_STRIDE") != null and common.findIntTarg(targs, "IT_LO") != null and hasResidentArgs(targs);
}

fn appendFcInt(out: *Resolved, slot: u32, val: i32) bool {
    if (out.n_ints >= custom.max_fc_ints) return false;
    out.ints[out.n_ints] = .{ .index = slot, .value = val };
    out.n_ints += 1;
    return true;
}

fn appendFcU32(out: *Resolved, slot: u32, val: u32) bool {
    return appendFcInt(out, slot, @bitCast(val));
}

fn appendFcBool(out: *Resolved, slot: u32, val: bool) bool {
    if (out.n_flags >= custom.max_fc_bools) return false;
    out.flags[out.n_flags] = .{ .index = slot, .value = val };
    out.n_flags += 1;
    return true;
}

fn appendPrimarySingleCodec(out: *Resolved, meta: CodecMeta, n: u32, hm: HashMaskPair) bool {
    if ((meta.win == .w18 or meta.win == .w16_18) and meta.cb != .pair1) return false;
    if (meta.cb == .pair1) {
        if (meta.win == .w18 and n < 44) return false;
        const pair = format.pair1Pair(.{ .n = n }) orelse return false;
        if (!appendFcBool(out, common.fc_a_is_pair1, true)) return false;
        if (!appendFcU32(out, common.fc_pair1_rot, pair.rot)) return false;
        if (!appendFcU32(out, common.fc_win_mask, meta.win.effectiveForRate(.{ .n = n }).mask())) return false;
        if (!appendFcU32(out, common.fc_pair1_mult, pair.mult)) return false;
        if (!appendFcU32(out, common.fc_pair1_mask0, pair.mask0)) return false;
        if (!appendFcU32(out, common.fc_pair1_mask1, pair.mask1)) return false;
        if (!appendFcBool(out, common.fc_fold_out, meta.fold_out)) return false;
        return true;
    }
    if (!appendFcBool(out, common.fc_a_is_pair1, false)) return false;
    if (!appendFcInt(out, common.fc_cb_kind, cbKindInt(meta.cb))) return false;
    if (!appendFcU32(out, common.fc_win_mask, meta.win.mask())) return false;
    if (!appendFcU32(out, common.fc_hash_mult, hm.mult)) return false;
    if (!appendFcU32(out, common.fc_hash_mask, hm.mask)) return false;
    if (!appendFcU32(out, common.fc_pair1_mask1, 0)) return false; // ODR-used inside `if (FC_B11)`
    if (!appendFcBool(out, common.fc_fold_out, meta.fold_out)) return false;
    return true;
}

fn appendSecondaryCodec(out: *Resolved, b_meta: CodecMeta, b_n: u32) bool {
    if ((b_meta.win == .w18 or b_meta.win == .w16_18) and b_meta.cb != .pair1) return false;
    if (b_meta.cb == .pair1) {
        if (b_meta.win == .w18 and b_n < 44) return false;
        const pair = format.pair1Pair(.{ .n = b_n }) orelse return false;
        if (!appendFcBool(out, common.fc_b_is_pair1, true)) return false;
        if (!appendFcU32(out, common.fc_b_pair1_rot, pair.rot)) return false;
        if (!appendFcU32(out, common.fc_b_win_mask, b_meta.win.effectiveForRate(.{ .n = b_n }).mask())) return false;
        if (!appendFcU32(out, common.fc_b_pair1_mult, pair.mult)) return false;
        if (!appendFcU32(out, common.fc_b_pair1_mask0, pair.mask0)) return false;
        if (!appendFcU32(out, common.fc_b_pair1_mask1, pair.mask1)) return false;
        if (!appendFcBool(out, common.fc_b_fold_out, b_meta.fold_out)) return false;
        return true;
    }
    const hm = lookupSingleHashMask(b_meta, b_n) orelse return false;
    if (!appendFcBool(out, common.fc_b_is_pair1, false)) return false;
    if (!appendFcInt(out, common.fc_b_cb_kind, cbKindInt(b_meta.cb))) return false;
    if (!appendFcU32(out, common.fc_b_win_mask, b_meta.win.mask())) return false;
    if (!appendFcU32(out, common.fc_b_hash_mult, hm.mult)) return false;
    if (!appendFcU32(out, common.fc_b_hash_mask, hm.mask)) return false;
    if (!appendFcU32(out, common.fc_b_pair1_mask1, 0)) return false; // ODR-used inside `if (FC_B15)`
    if (!appendFcBool(out, common.fc_b_fold_out, b_meta.fold_out)) return false;
    return true;
}

fn sortAndFinalize(out: *Resolved) bool {
    std.mem.sortUnstable(custom.Flag, out.flags[0..out.n_flags], {}, struct {
        fn lt(_: void, a: custom.Flag, b: custom.Flag) bool {
            return a.index < b.index;
        }
    }.lt);
    std.mem.sortUnstable(custom.IntConstant, out.ints[0..out.n_ints], {}, struct {
        fn lt(_: void, a: custom.IntConstant, b: custom.IntConstant) bool {
            return a.index < b.index;
        }
    }.lt);
    // Guard against duplicate FC slot indices across kernel params, Part A, and Part B.
    if (out.n_flags > 1) {
        for (1..out.n_flags) |i| {
            if (out.flags[i].index == out.flags[i - 1].index) return false;
        }
    }
    if (out.n_ints > 1) {
        for (1..out.n_ints) |i| {
            if (out.ints[i].index == out.ints[i - 1].index) return false;
        }
    }
    // Metal `MTLFunctionConstantValues` shares one index namespace across bool and int constants.
    var fi: usize = 0;
    var ii: usize = 0;
    while (fi < out.n_flags and ii < out.n_ints) {
        if (out.flags[fi].index == out.ints[ii].index) return false;
        if (out.flags[fi].index < out.ints[ii].index) fi += 1 else ii += 1;
    }
    out.finalizeHash() catch return false;
    return true;
}

/// Strips `[cbSuffix][_unfolded][winSuffix][_t<8hex>]` from a single-rate kernel name.
fn parseSingleRateName(name: []const u8) struct { base: []const u8, meta: CodecMeta } {
    var rest = name;
    var meta: CodecMeta = .{};

    // 1. Optional `_t<8hex>`
    if (rest.len > 10 and std.mem.eql(u8, rest[rest.len - 10 .. rest.len - 8], "_t") and isHex8(rest[rest.len - 8 ..])) {
        meta.digest = rest[rest.len - 8 ..];
        rest = rest[0 .. rest.len - 10];
    }
    // 2. Optional `_w<8..15>`
    if (std.mem.lastIndexOf(u8, rest, "_w")) |idx| {
        if (parseWindowBits(rest[idx + 2 ..])) |w| {
            if (w != .w16) {
                meta.win = w;
                rest = rest[0..idx];
            }
        }
    }
    // 3. Optional `_unfolded`
    if (std.mem.endsWith(u8, rest, "_unfolded")) {
        meta.fold_out = false;
        rest = rest[0 .. rest.len - "_unfolded".len];
    }
    // 4. Optional `_mcg` / `_alpha` / `_spec1` / `_std1` / `_pair1`
    const suffixes = [_]struct { s: []const u8, cb: format.Codebook }{
        .{ .s = "_mcg", .cb = .mcg },
        .{ .s = "_alpha", .cb = .alpha },
        .{ .s = "_spec1", .cb = .spec1 },
        .{ .s = "_std1", .cb = .std1 },
        .{ .s = "_pair1", .cb = .pair1 },
    };
    for (suffixes) |sf| {
        if (std.mem.endsWith(u8, rest, sf.s)) {
            meta.cb = sf.cb;
            rest = rest[0 .. rest.len - sf.s.len];
            break;
        }
    }
    return .{ .base = rest, .meta = meta };
}

/// Parses `<cb>_w<win>[_t<8hex>]` prefix from a `_`-delimited token slice; returns consumed byte length.
fn parseCbWinPrefix(s: []const u8, out_meta: *CodecMeta) ?usize {
    const sep1 = std.mem.indexOfScalar(u8, s, '_') orelse return null;
    const cb = parseCbName(s[0..sep1]) orelse return null;
    if (sep1 + 2 >= s.len or s[sep1 + 1] != 'w') return null;
    var end = sep1 + 2;
    while (end < s.len and std.ascii.isDigit(s[end])) end += 1;
    const win = parseWindowBits(s[sep1 + 2 .. end]) orelse return null;
    out_meta.* = .{ .cb = cb, .win = win, .fold_out = true };
    if (end + 10 <= s.len and std.mem.eql(u8, s[end .. end + 2], "_t") and isHex8(s[end + 2 .. end + 10])) {
        out_meta.digest = s[end + 2 .. end + 10];
        end += 10;
    }
    return end;
}

fn appendMixedPartA(out: *Resolved, meta: CodecMeta, table_id: i32, tile_major: bool, rate_masks: ClassRateMasks, is_down: bool, clamp_limit: ?i32) bool {
    if (!appendFcBool(out, common.fc_a_is_pair1, meta.cb == .pair1)) return false;
    // Always populate ODR-used scalar FCs (0 when `cb == .pair1`, dead-code-eliminated at PSO time).
    if (!appendFcInt(out, common.fc_cb_kind, cbKindInt(meta.cb))) return false;
    if (!appendFcInt(out, common.fc_table_id, table_id)) return false;
    if ((meta.win == .w18 or meta.win == .w16_18) and meta.cb != .pair1) return false;
    if (!appendFcU32(out, common.fc_win_mask, if (meta.win == .w16_18) 0x40000 else meta.win.mask())) return false;
    if (!appendFcBool(out, common.fc_fold_out, true)) return false;
    if (!appendFcBool(out, common.fc_tile_major, tile_major)) return false;
    if (!appendFcU32(out, common.fc_rate_mask_g, rate_masks.g)) return false;
    if (!is_down) {
        if (!appendFcU32(out, common.fc_rate_mask_u, rate_masks.u)) return false;
    }
    if (clamp_limit) |cl| {
        if (!appendFcInt(out, common.fc_clamp_limit, cl)) return false;
    }
    return true;
}

/// Strips optional trailing `_pclamp<mag>` or `_clamp<L>` suffix when `allow_clamp` is true.
fn stripClampSuffix(rest: *[]const u8, allow_clamp: bool) ?i32 {
    if (std.mem.lastIndexOf(u8, rest.*, "_pclamp")) |cidx| {
        if (!allow_clamp) return null;
        const mag = std.fmt.parseInt(i32, rest.*[cidx + 7 ..], 10) catch return null;
        if (mag <= 0 or mag > 128) return null;
        rest.* = rest.*[0..cidx];
        return common.post_silu_clamp_bias + mag;
    }
    if (std.mem.lastIndexOf(u8, rest.*, "_clamp")) |cidx| {
        if (!allow_clamp) return null;
        const val = std.fmt.parseInt(i32, rest.*[cidx + 6 ..], 10) catch return null;
        if (val < 0) return null;
        rest.* = rest.*[0..cidx];
        return val;
    }
    return 0;
}

fn rateBit(slice: []const i32, n: u32) ?u32 {
    for (slice, 0..) |r, i| if (r == @as(i32, @intCast(n))) return @as(u32, 1) << @intCast(i);
    return null;
}

fn validRateMask(mask: u32, meta: CodecMeta) bool {
    const rates = &common.served_scalar_rates;
    comptime std.debug.assert(rates.len <= 32);
    const all_bits: u32 = @truncate((@as(u64, 1) << rates.len) - 1);
    if ((mask & ~all_bits) != 0) return false;
    var rem = mask;
    while (rem != 0) {
        const bit: usize = @ctz(rem);
        rem &= rem - 1;
        if (lookupSingleHashMask(meta, @intCast(rates[bit])) == null) return false;
    }
    return true;
}

fn validClassRateMasks(masks: ClassRateMasks, meta: CodecMeta, is_down: bool) bool {
    if (masks.g == 0) return false;
    if (!is_down and masks.u == 0) return false;
    return validRateMask(masks.g, meta) and validRateMask(masks.u, meta);
}

/// Verifies every `_<g>x<u>` class token in `s` uses rates covered by both the unified mixed-rate switch
/// (`served_scalar_rates`) and `meta`'s codebook table, returning
/// bitmasks of active gate/down (`g`) and up (`u`) rate indices for PSO DCE.
fn parseClassRateMasks(s: []const u8, meta: CodecMeta) ?ClassRateMasks {
    const rates: []const i32 = &common.served_scalar_rates;
    var it = std.mem.splitScalar(u8, s, '_');
    var saw_any = false;
    var masks: ClassRateMasks = .{ .g = 0, .u = 0 };
    while (it.next()) |tok| {
        if (tok.len == 0) continue;
        const x_pos = std.mem.indexOfScalar(u8, tok, 'x') orelse return null;
        const g = std.fmt.parseInt(u32, tok[0..x_pos], 10) catch return null;
        const u = std.fmt.parseInt(u32, tok[x_pos + 1 ..], 10) catch return null;
        if (lookupSingleHashMask(meta, g) == null) return null;
        masks.g |= rateBit(rates, g) orelse return null;
        if (u != 0) {
            if (lookupSingleHashMask(meta, u) == null) return null;
            masks.u |= rateBit(rates, u) orelse return null;
        }
        saw_any = true;
    }
    return if (saw_any) masks else null;
}

fn resolveMixedRg(
    name: []const u8,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    // Format: sushi_trellis_rg_<kind>_<cb>_w<win>[_g<g>][_t<d>]_<classes>[_clamp<L>][_tm]
    var rest = name["sushi_trellis_rg_".len..];
    const kind_prefixes = [_]struct { p: []const u8, k: []const u8 }{
        .{ .p = "pair_prepared_", .k = "pair_prepared" },
        .{ .p = "down_prepared_", .k = "down_prepared" },
        .{ .p = "pair_", .k = "pair" },
        .{ .p = "down_", .k = "down" },
    };
    const kind = for (kind_prefixes) |kp| {
        if (std.mem.startsWith(u8, rest, kp.p)) {
            rest = rest[kp.p.len..];
            break kp.k;
        }
    } else return false;

    // Parse cb_w<win>
    const sep1 = std.mem.indexOfScalar(u8, rest, '_') orelse return false;
    const cb = parseCbName(rest[0..sep1]) orelse return false;
    if (sep1 + 2 >= rest.len or rest[sep1 + 1] != 'w') return false;
    var pos = sep1 + 2;
    while (pos < rest.len and std.ascii.isDigit(rest[pos])) pos += 1;
    const win = parseWindowBits(rest[sep1 + 2 .. pos]) orelse return false;
    rest = rest[pos..];

    var group: u32 = 0;
    if (std.mem.startsWith(u8, rest, "_g")) {
        var gend: usize = 2;
        while (gend < rest.len and std.ascii.isDigit(rest[gend])) gend += 1;
        group = std.fmt.parseInt(u32, rest[2..gend], 10) catch return false;
        rest = rest[gend..];
    }

    var meta: CodecMeta = .{ .cb = cb, .win = win, .fold_out = true };
    if (rest.len >= 10 and std.mem.eql(u8, rest[0..2], "_t") and isHex8(rest[2..10])) {
        meta.digest = rest[2..10];
        rest = rest[10..];
    }

    const resident = std.mem.endsWith(u8, rest, "_resident");
    if (resident) {
        if (!hasResidentArgs(targs)) return false;
        rest = rest[0 .. rest.len - "_resident".len];
    }
    var tile_major = false;
    if (std.mem.endsWith(u8, rest, "_tm")) {
        tile_major = true;
        rest = rest[0 .. rest.len - 3];
    }
    if (std.mem.endsWith(u8, rest, "_lr")) {
        if (group != 2 or !std.mem.eql(u8, kind, "pair_prepared") or !lowRegPairG2()) return false;
        rest = rest[0 .. rest.len - 3];
    }
    const clamp_limit = stripClampSuffix(&rest, std.mem.eql(u8, kind, "down")) orelse return false;
    const rate_masks = parseClassRateMasks(rest, meta) orelse return false;

    return resolveMixedRgTyped(.{
        .kind = kind,
        .codec = meta,
        .group = group,
        .resident = resident,
        .tile_major = tile_major,
        .clamp_limit = clamp_limit,
        .rate_masks = rate_masks,
    }, inputs, out_dtypes, targs, out);
}

/// 64-GPR occupancy cliff (generation 17 / Apple10 and later): the group-2 SIMD pair GEMV
/// uses its low-register body there; earlier generations keep the unrolled body.
fn lowRegPairG2() bool {
    return trellis_mod.policy.lowRegPairG2(device.current());
}

/// Direct typed resolver for mixed-rate standalone EXL3 kernels (`sushi_trellis_rg_*`).
pub fn resolveMixedRgTyped(
    q: MixedRgQuery,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    if (q.resident and !hasResidentArgs(targs)) return false;
    const is_down = std.mem.eql(u8, q.kind, "down");
    const is_down_kind = is_down or std.mem.eql(u8, q.kind, "down_prepared");
    if (!validClassRateMasks(q.rate_masks, q.codec, is_down_kind)) return false;
    if (q.clamp_limit < 0 or (q.clamp_limit != 0 and !is_down)) return false;
    const table_id = lookupMixedTableId(q.codec) orelse return false;
    var spec_name_buf: [128]u8 = undefined;
    const spec_name = if (q.group > 0)
        std.fmt.bufPrint(&spec_name_buf, "sushi_trellis_rg_{s}_g{d}{s}", .{ q.kind, q.group, if (std.mem.eql(u8, q.kind, "pair_prepared") and q.group == 2 and lowRegPairG2()) "_lr" else "" }) catch return false
    else
        std.fmt.bufPrint(&spec_name_buf, "sushi_trellis_rg_{s}", .{q.kind}) catch return false;

    if (!custom.resolveSpecs(&rg.rg_simd_specs, spec_name, inputs, out_dtypes, targs, out)) return false;
    const clamp_fc: ?i32 = if (is_down) q.clamp_limit else null;
    if (!appendMixedPartA(out, q.codec, table_id, q.tile_major, q.rate_masks, is_down_kind, clamp_fc)) return false;
    return sortAndFinalize(out);
}

fn resolveFusedFz(
    name: []const u8,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    // Format: sushi_trellis_fz_<stage>_<cb>_w<win>[_t<d>]_s<scb>_w<sw>_n<sn>[_t<sd>][_<classes>_g<g>][_clamp<L>][_one|_shared_rows|_snax|_smat][_tm]
    var rest = name["sushi_trellis_fz_".len..];
    const resident = std.mem.endsWith(u8, rest, "_resident");
    if (resident) {
        if (!hasResidentArgs(targs)) return false;
        rest = rest[0 .. rest.len - "_resident".len];
    }
    if (std.mem.startsWith(u8, rest, "prep_")) {
        if (resident) return false;
        const spec_name = if (std.mem.indexOf(u8, rest, "_snax") != null or std.mem.indexOf(u8, rest, "_smat") != null) "sushi_trellis_fz_prep_snax" else "sushi_trellis_fz_prep";
        return custom.resolveSpecs(&rg.fz_simd_specs, spec_name, inputs, out_dtypes, targs, out);
    }
    if (std.mem.startsWith(u8, rest, "mid_lora_") or std.mem.startsWith(u8, rest, "mid_")) {
        const is_lora = std.mem.startsWith(u8, rest, "mid_lora_");
        if (is_lora and resident) return false;
        const limit: i32 = if (std.mem.lastIndexOf(u8, rest, "_pclamp")) |cidx| blk: {
            var lim_end = cidx + 7;
            while (lim_end < rest.len and std.ascii.isDigit(rest[lim_end])) lim_end += 1;
            const mag = std.fmt.parseInt(i32, rest[cidx + 7 .. lim_end], 10) catch return false;
            if (mag <= 0 or mag > 128) return false;
            break :blk common.post_silu_clamp_bias + mag;
        } else blk: {
            const cidx = std.mem.lastIndexOf(u8, rest, "_clamp") orelse return false;
            var lim_end = cidx + 6;
            while (lim_end < rest.len and std.ascii.isDigit(rest[lim_end])) lim_end += 1;
            const val = std.fmt.parseInt(i32, rest[cidx + 6 .. lim_end], 10) catch return false;
            if (val < 0) return false;
            break :blk val;
        };
        const is_snax = std.mem.indexOf(u8, rest, "_snax") != null or std.mem.indexOf(u8, rest, "_smat") != null;
        const spec_name = if (is_lora)
            (if (is_snax) "sushi_trellis_fz_mid_lora_snax" else "sushi_trellis_fz_mid_lora")
        else
            (if (is_snax) "sushi_trellis_fz_mid_snax" else "sushi_trellis_fz_mid");
        if (!custom.resolveSpecs(&rg.fz_simd_specs, spec_name, inputs, out_dtypes, targs, out)) return false;
        if (!appendFcInt(out, common.fc_clamp_limit, limit)) return false;
        return sortAndFinalize(out);
    }
    const is_down = if (std.mem.startsWith(u8, rest, "pair_")) blk: {
        rest = rest["pair_".len..];
        break :blk false;
    } else if (std.mem.startsWith(u8, rest, "down_")) blk: {
        rest = rest["down_".len..];
        break :blk true;
    } else return false;

    var a_meta: CodecMeta = .{};
    const a_len = parseCbWinPrefix(rest, &a_meta) orelse return false;
    rest = rest[a_len..];
    if (!std.mem.startsWith(u8, rest, "_s")) return false;
    rest = rest[2..];

    var b_meta: CodecMeta = .{};
    // Parse <scb>_w<sw>_n<sn>[_t<sd>]
    const bu1 = std.mem.indexOfScalar(u8, rest, '_') orelse return false;
    b_meta.cb = parseCbName(rest[0..bu1]) orelse return false;
    if (bu1 + 2 >= rest.len or rest[bu1 + 1] != 'w') return false;
    var bp = bu1 + 2;
    while (bp < rest.len and std.ascii.isDigit(rest[bp])) bp += 1;
    b_meta.win = parseWindowBits(rest[bu1 + 2 .. bp]) orelse return false;
    if (bp + 2 >= rest.len or !std.mem.eql(u8, rest[bp .. bp + 2], "_n")) return false;
    bp += 2;
    const n_start = bp;
    while (bp < rest.len and std.ascii.isDigit(rest[bp])) bp += 1;
    const sn = std.fmt.parseInt(u32, rest[n_start..bp], 10) catch return false;
    if (bp + 10 <= rest.len and std.mem.eql(u8, rest[bp .. bp + 2], "_t") and isHex8(rest[bp + 2 .. bp + 10])) {
        b_meta.digest = rest[bp + 2 .. bp + 10];
        bp += 10;
    }
    rest = rest[bp..];

    var tile_major = false;
    if (std.mem.endsWith(u8, rest, "_tm")) {
        tile_major = true;
        rest = rest[0 .. rest.len - 3];
    }
    const has_lr = std.mem.endsWith(u8, rest, "_lr");
    if (has_lr) {
        rest = rest[0 .. rest.len - 3];
    }
    var b_mode: FzPartBMode = .lane;
    if (std.mem.endsWith(u8, rest, "_shared_rows")) {
        b_mode = .shared_rows;
        rest = rest[0 .. rest.len - "_shared_rows".len];
    } else if (std.mem.endsWith(u8, rest, "_one")) {
        b_mode = .one;
        rest = rest[0 .. rest.len - "_one".len];
    } else if (std.mem.endsWith(u8, rest, "_smat")) {
        b_mode = .smat;
        rest = rest[0 .. rest.len - "_smat".len];
    } else if (std.mem.endsWith(u8, rest, "_snax")) {
        b_mode = .snax;
        rest = rest[0 .. rest.len - "_snax".len];
    }
    const gidx = std.mem.lastIndexOf(u8, rest, "_g") orelse return false;
    const group = std.fmt.parseInt(u32, rest[gidx + 2 ..], 10) catch return false;
    if (has_lr and (is_down or group != 2 or b_mode == .smat or b_mode == .snax or !lowRegPairG2())) return false;
    const classes_s = rest[0..gidx];
    const rate_masks = parseClassRateMasks(classes_s, a_meta) orelse return false;

    return resolveFusedFzTyped(.{
        .is_down = is_down,
        .a_codec = a_meta,
        .b_codec = b_meta,
        .b_rate_n = sn,
        .group = group,
        .resident = resident,
        .tile_major = tile_major,
        .b_mode = b_mode,
        .rate_masks = rate_masks,
    }, inputs, out_dtypes, targs, out);
}

/// Direct typed resolver for fused DSv41 EXL3 pair/down stages (`sushi_trellis_fz_{pair,down}_*`).
pub fn resolveFusedFzTyped(
    q: FusedFzQuery,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    if (q.resident and !hasResidentArgs(targs)) return false;
    if (!validClassRateMasks(q.rate_masks, q.a_codec, q.is_down)) return false;
    if (!common.admittedSingleRate(q.b_codec.cb, q.b_rate_n)) return false;
    if (common.findIntTarg(targs, "S_NHW") != @as(i32, @intCast(q.b_rate_n))) return false;

    const a_tid = lookupMixedTableId(q.a_codec) orelse return false;
    const is_snax = q.b_mode == .snax;
    const is_smat = q.b_mode == .smat;
    var simd_b_mode: i32 = 0;
    switch (q.b_mode) {
        .snax, .smat => {
            // Validate `srcFzSnaxStage` / `srcFzSmatStage` fixed geometry (`ROW_CAP=16`, `UNR<=2`, `KPH=1`, `TGRP=4`, `FOLD=0`, `S_GROUPS=1`,
            // and `KT = S_IDIM / S_NSPLIT / 16` divisible by `S_UNR` so the unrolled k-loop stays in bounds).
            const s_rows = common.findIntTarg(targs, "S_ROWS") orelse return false;
            const s_unr = common.findIntTarg(targs, "S_UNR") orelse return false;
            const s_idim = common.findIntTarg(targs, "S_IDIM") orelse return false;
            const s_nsplit = common.findIntTarg(targs, "S_NSPLIT") orelse return false;
            if (s_rows < 1 or s_rows > 16 or (s_unr != 1 and s_unr != 2)) return false;
            if (s_idim <= 0 or s_nsplit <= 0 or @rem(s_idim, s_nsplit * 16 * s_unr) != 0) return false;
            if (common.findIntTarg(targs, "S_TGRP") != 4 or common.findIntTarg(targs, "S_KPH") != 1 or common.findIntTarg(targs, "S_FOLD") != 0) return false;
            if (common.findIntTarg(targs, "S_GROUPS") != 1) return false;
        },
        .lane => simd_b_mode = 0,
        .one => simd_b_mode = 1,
        .shared_rows => {
            const sr = common.findIntTarg(targs, "S_SHARED_ROWS") orelse return false;
            if (sr >= 2 and sr <= 4) simd_b_mode = sr else return false;
        },
    }

    var spec_buf: [128]u8 = undefined;
    const stage_s = if (q.is_down) "down" else "pair";
    const mode_s = if (is_snax) "_snax" else if (is_smat) "_smat" else "";
    const lr_s = if (!is_snax and !is_smat and !q.is_down and q.group == 2 and lowRegPairG2()) "_lr" else "";
    const spec_name = if (q.group > 0)
        std.fmt.bufPrint(&spec_buf, "sushi_trellis_fz_{s}_g{d}{s}{s}", .{ stage_s, q.group, mode_s, lr_s }) catch return false
    else
        std.fmt.bufPrint(&spec_buf, "sushi_trellis_fz_{s}{s}", .{ stage_s, mode_s }) catch return false;

    if (!custom.resolveSpecs(if (is_snax) &rg.fz_nax_specs else &rg.fz_simd_specs, spec_name, inputs, out_dtypes, targs, out)) return false;
    if (!appendMixedPartA(out, q.a_codec, a_tid, q.tile_major, q.rate_masks, q.is_down, null)) return false;
    if (!is_snax and !is_smat) {
        if (!appendFcInt(out, common.fc_b_mode, simd_b_mode)) return false;
    }
    if (!appendSecondaryCodec(out, q.b_codec, q.b_rate_n)) return false;
    return sortAndFinalize(out);
}

fn resolveFoldGatedOrRg(
    name: []const u8,
    mixed: bool,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    const prefix = if (mixed) "sushi_rg_fold_" else "sushi_gated_fold_";
    var rest = name[prefix.len..];
    const kind: common.RgKind = if (mixed and std.mem.startsWith(u8, rest, "pair_prepared_")) blk: {
        rest = rest["pair_prepared_".len..];
        break :blk .pair_prepared;
    } else if (std.mem.startsWith(u8, rest, "down_prepared_")) blk: {
        rest = rest["down_prepared_".len..];
        break :blk .down_prepared;
    } else if (mixed and std.mem.startsWith(u8, rest, "pair_split_")) blk: {
        rest = rest["pair_split_".len..];
        break :blk .pair_split;
    } else if (std.mem.startsWith(u8, rest, "pair_")) blk: {
        rest = rest["pair_".len..];
        break :blk .pair;
    } else if (std.mem.startsWith(u8, rest, "down_")) blk: {
        rest = rest["down_".len..];
        break :blk .down;
    } else return false;
    const is_down = (kind == .down or kind == .down_prepared);

    var a_meta: CodecMeta = .{};
    const a_len = parseCbWinPrefix(rest, &a_meta) orelse return false;
    rest = rest[a_len..];

    // Optional `_tr_simd_<scb>_w<sw>_n<ngu>_<ndn>[_t<sd>]` or `_tr_<scb>_w<sw>_n<ngu>_<ndn>[_t<sd>]` at the end
    var has_tr = false;
    var tr_simd = false;
    var b_meta: CodecMeta = .{};
    var b_n: u32 = 0;
    const tr_match: ?struct { idx: usize, skip: usize, simd: bool } = if (std.mem.indexOf(u8, rest, "_tr_simd_")) |idx|
        .{ .idx = idx, .skip = "_tr_simd_".len, .simd = true }
    else if (std.mem.indexOf(u8, rest, "_tr_")) |idx|
        .{ .idx = idx, .skip = "_tr_".len, .simd = false }
    else
        null;
    if (tr_match) |tm| {
        has_tr = true;
        tr_simd = tm.simd;
        var tr_s = rest[tm.idx + tm.skip ..];
        rest = rest[0..tm.idx];
        const bu1 = std.mem.indexOfScalar(u8, tr_s, '_') orelse return false;
        b_meta.cb = parseCbName(tr_s[0..bu1]) orelse return false;
        if (bu1 + 2 >= tr_s.len or tr_s[bu1 + 1] != 'w') return false;
        var bp = bu1 + 2;
        while (bp < tr_s.len and std.ascii.isDigit(tr_s[bp])) bp += 1;
        b_meta.win = parseWindowBits(tr_s[bu1 + 2 .. bp]) orelse return false;
        if (bp + 2 >= tr_s.len or !std.mem.eql(u8, tr_s[bp .. bp + 2], "_n")) return false;
        bp += 2;
        const g0 = bp;
        while (bp < tr_s.len and std.ascii.isDigit(tr_s[bp])) bp += 1;
        const n_gu = std.fmt.parseInt(u32, tr_s[g0..bp], 10) catch return false;
        if (bp >= tr_s.len or tr_s[bp] != '_') return false;
        bp += 1;
        const d0 = bp;
        while (bp < tr_s.len and std.ascii.isDigit(tr_s[bp])) bp += 1;
        const n_dn = std.fmt.parseInt(u32, tr_s[d0..bp], 10) catch return false;
        b_n = if (is_down) n_dn else n_gu;
        if (bp + 10 <= tr_s.len and std.mem.eql(u8, tr_s[bp .. bp + 2], "_t") and isHex8(tr_s[bp + 2 .. bp + 10])) {
            b_meta.digest = tr_s[bp + 2 .. bp + 10];
            bp += 10;
        }
        if (bp != tr_s.len) return false;
    }

    var tile_major = false;
    if (mixed and std.mem.endsWith(u8, rest, "_tm")) {
        tile_major = true;
        rest = rest[0 .. rest.len - 3];
    }
    var with_logit = false;
    if (std.mem.endsWith(u8, rest, "_logit")) {
        with_logit = true;
        rest = rest[0 .. rest.len - "_logit".len];
    }
    const clamp_limit: i32 = if (mixed) (stripClampSuffix(&rest, kind == .down) orelse return false) else 0;
    var rate_masks: ClassRateMasks = .{ .g = 0, .u = 0 };
    if (mixed) {
        rate_masks = parseClassRateMasks(rest, a_meta) orelse return false;
    } else if (rest.len != 0) {
        return false;
    }

    return resolveFoldTyped(.{
        .mixed = mixed,
        .kind = kind,
        .a_codec = a_meta,
        .tile_major = tile_major,
        .with_logit = with_logit,
        .clamp_limit = clamp_limit,
        .rate_masks = rate_masks,
        .has_tr = has_tr,
        .tr_simd = tr_simd,
        .b_codec = b_meta,
        .b_rate_n = b_n,
    }, inputs, out_dtypes, targs, out);
}

/// Direct typed resolver for Qwen4 folded EXL3 kernels (`sushi_rg_fold_*`, `sushi_gated_fold_*`).
pub fn resolveFoldTyped(
    q: FoldQuery,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    if (q.clamp_limit < 0 or (q.clamp_limit != 0 and (!q.mixed or q.kind != .down))) return false;
    if (!q.mixed and q.tile_major) return false;
    const prefix = if (q.mixed) "sushi_rg_fold_" else "sushi_gated_fold_";
    const is_down = (q.kind == .down or q.kind == .down_prepared);
    if (q.mixed and !validClassRateMasks(q.rate_masks, q.a_codec, is_down)) return false;

    // Validate uniform Part A NHW across all admitted rates (57 scalar / 21 PAIR1)
    var a_hm_single: HashMaskPair = .{ .mult = 0, .mask = 0 };
    var a_nhw: u32 = 0;
    var a_tid: i32 = 0;
    if (q.mixed) {
        a_tid = lookupMixedTableId(q.a_codec) orelse return false;
    } else {
        const nhw_i = common.findIntTarg(targs, "NHW") orelse return false;
        if (nhw_i <= 0) return false;
        a_nhw = @intCast(nhw_i);
        if (!common.admittedSingleRate(q.a_codec.cb, a_nhw)) return false;
        a_hm_single = lookupSingleHashMask(q.a_codec, a_nhw) orelse return false;
    }

    var spec_buf: [128]u8 = undefined;
    if (q.has_tr) {
        // Verify shared_trellis fixed geometry (`S_TGRP=4, S_KPH=1, S_GROUPS=1, S_FOLD=0, 1<=S_ROWS<=16, PREP_F=4096h`) and admitted rate.
        const s_rows = common.findIntTarg(targs, "S_ROWS") orelse return false;
        if (s_rows < 1 or s_rows > 16) return false;
        if (common.findIntTarg(targs, "S_TGRP") != 4 or common.findIntTarg(targs, "S_KPH") != 1) return false;
        if (!q.tr_simd and common.findIntTarg(targs, "S_UNR") != 2) return false;
        if (common.findIntTarg(targs, "S_GROUPS") != 1 or common.findIntTarg(targs, "S_FOLD") != 0) return false;
        const s_idim = common.findIntTarg(targs, "S_IDIM") orelse return false;
        const s_odim = common.findIntTarg(targs, "S_ODIM") orelse return false;
        const s_nsplit = common.findIntTarg(targs, "S_NSPLIT") orelse return false;
        if (s_idim <= 0 or s_odim <= 0 or s_nsplit <= 0 or @rem(s_idim, 128) != 0 or @rem(s_odim, 128) != 0 or @rem(@as(i64, s_idim), @as(i64, s_nsplit) * 32) != 0) return false;
        const s_chunk = common.findIntTarg(targs, "S_CHUNK") orelse return false;
        if (s_chunk < 128 or @rem(s_chunk, 128) != 0 or @as(i64, s_rows) * @as(i64, s_chunk) > common.tg_caps.rows_prep_halves) return false;
        if (!common.admittedSingleRate(q.b_codec.cb, q.b_rate_n)) return false;
        if (common.findIntTarg(targs, "S_NHW") != @as(i32, @intCast(q.b_rate_n))) return false;
        const spec_name = std.fmt.bufPrint(&spec_buf, "{s}{s}{s}{s}", .{
            prefix,
            @tagName(q.kind),
            if (q.with_logit) "_logit" else "",
            if (q.tr_simd) "_tr_simd" else "_tr",
        }) catch return false;
        if (!custom.resolveSpecs(if (q.tr_simd) &rg.fz_simd_specs else &rg.fz_nax_specs, spec_name, inputs, out_dtypes, targs, out)) return false;
        if (!appendSecondaryCodec(out, q.b_codec, q.b_rate_n)) return false;
    } else {
        const spec_name = std.fmt.bufPrint(&spec_buf, "{s}{s}{s}", .{
            prefix,
            @tagName(q.kind),
            if (q.with_logit) "_logit" else "",
        }) catch return false;
        if (!custom.resolveSpecs(&rg.fz_simd_specs, spec_name, inputs, out_dtypes, targs, out)) return false;
    }

    if (q.mixed) {
        const clamp_fc: ?i32 = if (q.kind == .down) q.clamp_limit else null;
        if (!appendMixedPartA(out, q.a_codec, a_tid, q.tile_major, q.rate_masks, is_down, clamp_fc)) return false;
    } else {
        var single_meta = q.a_codec;
        single_meta.fold_out = true;
        if (!appendPrimarySingleCodec(out, single_meta, a_nhw, a_hm_single)) return false;
    }
    return sortAndFinalize(out);
}

fn findDtypeTarg(targs: []const RuntimeTarg, name: []const u8) ?Dtype {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name) and ta.value == .dtype) return ta.value.dtype;
    }
    return null;
}

fn resolveSingleRate(
    name: []const u8,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    const parsed = parseSingleRateName(name);
    return resolveSingleRateTyped(.{ .base = parsed.base, .codec = parsed.meta }, inputs, out_dtypes, targs, out);
}

/// Direct typed resolver for single-rate EXL3 kernels (`sushi_trellis_*`, `sushi_lane_*`, `sushi_down_*`, `sushi_prefill_grid_transpose`).
pub fn resolveSingleRateTyped(
    q: SingleRateQuery,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    const parsed = .{ .base = q.base, .meta = q.codec };
    const nhw_i = common.findIntTarg(targs, "NHW") orelse return false;
    if (nhw_i < format.Rate.min_n or nhw_i > format.Rate.max_n or (nhw_i & 1) != 0) return false;
    const nhw: u32 = @intCast(nhw_i);
    const hm = lookupSingleHashMask(parsed.meta, nhw) orelse return false;

    const mapped_base: []const u8 = if (std.mem.eql(u8, parsed.base, "sushi_trellis_rows_columns")) blk: {
        if (!hasResidentArgs(targs)) return false;
        break :blk "sushi_trellis_rows";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_rows_nax_columns")) blk: {
        if (!hasResidentArgs(targs)) return false;
        break :blk "sushi_trellis_rows_nax";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_rows_nax_rope_columns")) blk: {
        if (!hasResidentArgs(targs)) return false;
        break :blk "sushi_trellis_rows_nax_rope";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_dense_nax_i8_columns")) blk: {
        if (!hasResidentArgs(targs)) return false;
        break :blk "sushi_trellis_dense_nax_i8";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_dense_row32_i8_columns")) blk: {
        if (!hasResidentArgs(targs)) return false;
        break :blk "sushi_trellis_dense_row32_i8";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_trunk_columns_nax")) blk: {
        if (!hasResidentArgs(targs)) return false;
        break :blk "sushi_trellis_trunk_dense_nax";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_pm")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_tm";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_kpar")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_kpar";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_kpar_pm")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_kpar_tm";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_i8")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_i8";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_i8_pm")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_i8_tm";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_i8_bn64")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_i8_bn64";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_i8_pm_bn64")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_i8_tm_bn64";
    } else if (std.mem.eql(u8, parsed.base, "sushi_trellis_resident_gemm_i8_pm_bn64_4sg")) blk: {
        if (!hasResidentGemmArgs(targs)) return false;
        break :blk "sushi_trellis_k4_gemm_nax_i8_tm_bn64_4sg";
    } else parsed.base;

    const spec_name = if (std.mem.eql(u8, mapped_base, "sushi_trellis_pair_gemv_prepared_grouped_g2") and lowRegPairG2())
        "sushi_trellis_pair_gemv_prepared_grouped_g2_lr"
    else
        mapped_base;

    // For `project_rows` SIMD/SMAT/NAX, synthesize the `ROW_CAP` CT param from runtime `ROWS` / `TGRP` / `KPH`.
    var aug_targs: [64]RuntimeTarg = undefined;
    var active_targs: []const RuntimeTarg = targs;
    const is_rows_nax = std.mem.startsWith(u8, mapped_base, "sushi_trellis_rows_nax");
    const is_rows_smat = std.mem.startsWith(u8, mapped_base, "sushi_trellis_rows_smat");
    const is_rows_simd = !is_rows_nax and !is_rows_smat and std.mem.startsWith(u8, mapped_base, "sushi_trellis_rows") and !std.mem.startsWith(u8, mapped_base, "sushi_trellis_rows_finish");
    if (is_rows_simd or is_rows_smat or is_rows_nax) {
        if (targs.len + 1 > aug_targs.len) return false;
        @memcpy(aug_targs[0..targs.len], targs);
        const rows = common.findIntTarg(targs, "ROWS") orelse return false;
        const chunk = common.findIntTarg(targs, "CHUNK") orelse return false;
        if (chunk <= 0 or @as(i64, rows) * @as(i64, chunk) > common.tg_caps.rows_prep_halves) return false;
        if (std.mem.indexOf(u8, parsed.base, "_pend") != null) {
            if (common.findIntTarg(targs, "GROUPS") != 1) return false;
        }
        if (std.mem.indexOf(u8, parsed.base, "_counted_pair") != null) {
            if (common.findIntTarg(targs, "GROUPS") != 2) return false;
        }
        if (std.mem.indexOf(u8, parsed.base, "_counted_rms") != null) {
            const odim = common.findIntTarg(targs, "ODIM") orelse return false;
            if (odim <= 0 or odim > common.tg_caps.rms_fin or @rem(odim, 128) != 0) return false;
        }
        const cap: i32 = if (is_rows_nax) blk: {
            if (std.mem.indexOf(u8, parsed.base, "_counted") != null) {
                if (rows < 1 or rows > 8) return false;
                if (rows == 1 and std.mem.indexOf(u8, parsed.base, "_rms") != null) break :blk 1;
                break :blk if (rows <= 4) 4 else 8;
            }
            const kph = common.findIntTarg(targs, "KPH") orelse return false;
            if (common.findIntTarg(targs, "TGRP") == 8) {
                const odim = common.findIntTarg(targs, "ODIM") orelse return false;
                const nsplit = common.findIntTarg(targs, "NSPLIT") orelse return false;
                const idim = common.findIntTarg(targs, "IDIM") orelse return false;
                if (idim <= 0 or nsplit <= 1 or @rem(@as(i64, idim), @as(i64, nsplit) * 128) != 0 or
                    @rem(chunk, 128) != 0) return false;
                if (rows != 1 or kph != 1 or chunk > trellis_mod.project_rows.NAX_WIDE_CHUNK or
                    odim <= 0 or @rem(odim, 256) != 0 or common.findIntTarg(targs, "FOLD") != 0 or
                    common.findIntTarg(targs, "GROUPS") != 1 or common.findIntTarg(targs, "SB1") != odim)
                    return false;
                break :blk 1;
            }
            if (rows < 1 or rows > 16) return false;
            if (kph == 4 and rows <= 8) break :blk 8;
            if (kph == 2 and rows <= 8 and @as(i64, rows) * @as(i64, chunk) <= @divExact(common.tg_caps.rows_prep_halves, 2)) break :blk 8;
            break :blk 16;
        } else if (is_rows_smat) blk: {
            if (common.findIntTarg(targs, "TGRP") != 4) return false;
            const idim = common.findIntTarg(targs, "IDIM") orelse return false;
            const nsplit = common.findIntTarg(targs, "NSPLIT") orelse return false;
            if (idim <= 0 or nsplit <= 0 or @rem(@as(i64, idim), @as(i64, nsplit) * 32) != 0 or @rem(chunk, 32) != 0) return false;
            if (std.mem.indexOf(u8, parsed.base, "_counted") != null) {
                if (rows < 1 or rows > 4) return false;
                break :blk 4;
            }
            if (rows < 1 or rows > 16) return false;
            if (std.mem.indexOf(u8, parsed.base, "_pend") != null or std.mem.indexOf(u8, parsed.base, "_thru") != null) break :blk 16;
            break :blk if (rows <= 8) 8 else 16;
        } else blk: {
            const tgrp = common.findIntTarg(targs, "TGRP") orelse return false;
            if (rows < 1 or rows > 8) return false;
            if (tgrp == 1) {
                if (rows != 1) return false;
                break :blk 1;
            }
            break :blk if (rows <= 4) 4 else 8;
        };
        aug_targs[targs.len] = .{ .name = "ROW_CAP", .value = .{ .int = cap } };
        active_targs = aug_targs[0 .. targs.len + 1];

        // Enforce cross-param dtype/cap invariants that moved out of CT variant filters when OutT/XT/X/Y/FIN folded to FCs.
        const is_plain_or_dyn_or_pend = std.mem.eql(u8, mapped_base, "sushi_trellis_rows") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_pend") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_smat") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_smat_dyn") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_nax") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_nax_dyn") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_nax_pend");
        if (is_plain_or_dyn_or_pend) {
            if (out_dtypes.len < 1) return false;
            const out_t = findDtypeTarg(targs, "OutT") orelse return false;
            const y_t = out_dtypes[0];
            if (y_t != .float32 and y_t != out_t) return false;
            if (std.mem.eql(u8, mapped_base, "sushi_trellis_rows_nax_dyn")) {
                // The direct partial path writes float4 vectors across a full 128-column tile.
                const odim = common.findIntTarg(targs, "ODIM") orelse return false;
                if (odim <= 0 or @rem(odim, 128) != 0 or common.findIntTarg(targs, "TGRP") != 4) return false;
                if (common.findIntTarg(targs, "FOLD") == 0 and y_t != .float32) return false;
            }
            if (is_rows_simd) {
                const tgrp = common.findIntTarg(targs, "TGRP") orelse return false;
                if (tgrp < 4 and y_t != .float32) return false;
            }
            if (std.mem.endsWith(u8, mapped_base, "_pend")) {
                const xt = findDtypeTarg(targs, "XT") orelse return false;
                if (out_t != xt) return false;
                if (is_rows_simd) {
                    const tgrp = common.findIntTarg(targs, "TGRP") orelse return false;
                    const kph = common.findIntTarg(targs, "KPH") orelse return false;
                    if (cap == 4 and tgrp == 4 and kph == 4 and (out_t != .bfloat16 or y_t != .float32)) return false;
                }
            }
            if (is_rows_nax and cap == 1 and (out_t != .bfloat16 or y_t != .float32)) return false;
        } else if (std.mem.eql(u8, mapped_base, "sushi_trellis_rows_thru_counted") or
            std.mem.eql(u8, mapped_base, "sushi_trellis_rows_nax_thru_counted"))
        {
            if (inputs.len < 1 or out_dtypes.len < 2) return false;
            const out_t = findDtypeTarg(targs, "OutT") orelse return false;
            const x_t = inputs[0].dtype;
            const fin_t = out_dtypes[1];
            if (out_t == .float32) {
                if (x_t != .bfloat16 or fin_t != .float32 or cap > 4) return false;
            } else {
                if (x_t == .bfloat16 and (fin_t != .bfloat16 or cap > 4)) return false;
            }
        }
    }

    const matched = if (is_rows_nax)
        custom.resolveSpecs(&dense.rows_nax_specs, spec_name, inputs, out_dtypes, active_targs, out)
    else if (is_rows_simd or is_rows_smat)
        custom.resolveSpecs(&dense.rows_simd_specs, spec_name, inputs, out_dtypes, active_targs, out)
    else
        custom.resolveSpecs(&dense.gemm_nax_specs, spec_name, inputs, out_dtypes, active_targs, out) or
            custom.resolveSpecs(&moe.single_simd_specs, spec_name, inputs, out_dtypes, active_targs, out);

    if (!matched) return false;

    if (!appendPrimarySingleCodec(out, parsed.meta, nhw, hm)) return false;
    return sortAndFinalize(out);
}

pub fn resolve(
    name: []const u8,
    inputs: []const RuntimeInput,
    out_dtypes: []const Dtype,
    targs: []const RuntimeTarg,
    out: *Resolved,
) bool {
    // 1. Static non-codebook EXL3 kernels (utility + rows_finish*)
    // Resident mid variants share the base AIR function with `OT_STRIDE`/`OT_LO` function constants.
    const resident_static = std.mem.endsWith(u8, name, "_resident");
    const static_name = if (resident_static) name[0 .. name.len - "_resident".len] else name;
    if (std.mem.eql(u8, static_name, "sushi_trellis_rg_mid")) {
        if (resident_static and !hasResidentArgs(targs)) return false;
        if (!custom.resolveSpecs(&moe.static_simd_specs, static_name, inputs, out_dtypes, targs, out)) return false;
        if (!appendFcInt(out, common.fc_clamp_limit, 0)) return false;
        return sortAndFinalize(out);
    }
    if (resident_static) {
        if (std.mem.eql(u8, static_name, "sushi_trellis_mid_swiglu") or
            std.mem.eql(u8, static_name, "sushi_trellis_mid_swiglu_i8") or
            std.mem.startsWith(u8, static_name, "sushi_trellis_fz_prefill_mid"))
        {
            if (!hasResidentArgs(targs)) return false;
            if (custom.resolveSpecs(&moe.static_simd_specs, static_name, inputs, out_dtypes, targs, out)) return true;
        }
    } else {
        if (custom.resolveSpecs(&moe.static_simd_specs, name, inputs, out_dtypes, targs, out)) return true;
        if (custom.resolveSpecs(&dense.rows_finish_specs, name, inputs, out_dtypes, targs, out)) return true;
        if (custom.resolveSpecs(&dense.stq_embed_specs, name, inputs, out_dtypes, targs, out)) return true;
        if (custom.resolveSpecs(&dense.dense_i8_nax_static_specs, name, inputs, out_dtypes, targs, out)) return true;
    }

    // 2. Dynamic clamped mid (`sushi_trellis_rg_mid_clamp<L>`, `sushi_trellis_rg_mid_pclamp<L>`)
    if (std.mem.startsWith(u8, static_name, "sushi_trellis_rg_mid_clamp")) {
        if (resident_static and !hasResidentArgs(targs)) return false;
        const limit = std.fmt.parseInt(i32, static_name["sushi_trellis_rg_mid_clamp".len..], 10) catch return false;
        if (limit < 0) return false;
        if (!custom.resolveSpecs(&moe.static_simd_specs, "sushi_trellis_rg_mid", inputs, out_dtypes, targs, out)) return false;
        if (!appendFcInt(out, common.fc_clamp_limit, limit)) return false;
        return sortAndFinalize(out);
    }
    if (std.mem.startsWith(u8, static_name, "sushi_trellis_rg_mid_pclamp")) {
        if (resident_static and !hasResidentArgs(targs)) return false;
        const mag = std.fmt.parseInt(i32, static_name["sushi_trellis_rg_mid_pclamp".len..], 10) catch return false;
        if (mag <= 0 or mag > 128) return false;
        if (!custom.resolveSpecs(&moe.static_simd_specs, "sushi_trellis_rg_mid", inputs, out_dtypes, targs, out)) return false;
        if (!appendFcInt(out, common.fc_clamp_limit, common.post_silu_clamp_bias + mag)) return false;
        return sortAndFinalize(out);
    }

    // 3. Mixed-rate standalone (`sushi_trellis_rg_{pair|down|pair_prepared|down_prepared}_...`)
    if (std.mem.startsWith(u8, name, "sushi_trellis_rg_")) {
        return resolveMixedRg(name, inputs, out_dtypes, targs, out);
    }

    // 4. DSv41 fused (`sushi_trellis_fz_{prep|pair|mid|down}_...`)
    if (std.mem.startsWith(u8, name, "sushi_trellis_fz_")) {
        return resolveFusedFz(name, inputs, out_dtypes, targs, out);
    }

    // 5. Qwen4 folded (`sushi_rg_fold_*`, `sushi_gated_fold_*`)
    if (std.mem.startsWith(u8, name, "sushi_rg_fold_")) {
        return resolveFoldGatedOrRg(name, true, inputs, out_dtypes, targs, out);
    }
    if (std.mem.startsWith(u8, name, "sushi_gated_fold_")) {
        return resolveFoldGatedOrRg(name, false, inputs, out_dtypes, targs, out);
    }

    // 6. Single-rate codebook kernels (`sushi_trellis_*`, `sushi_lane_*`, `sushi_down_*`, `sushi_prefill_grid_transpose*`)
    if (std.mem.startsWith(u8, name, "sushi_trellis_") or
        std.mem.startsWith(u8, name, "sushi_lane_") or
        std.mem.startsWith(u8, name, "sushi_down_") or
        std.mem.startsWith(u8, name, "sushi_prefill_grid_transpose"))
    {
        return resolveSingleRate(name, inputs, out_dtypes, targs, out);
    }

    return false;
}

pub fn visitFunctions(ctx: anytype, comptime onName: fn (@TypeOf(ctx), []const u8) anyerror!void) !void {
    try custom.visitSpecs(&moe.static_simd_specs, ctx, onName);
    try custom.visitSpecs(&moe.single_simd_specs, ctx, onName);
    try custom.visitSpecs(&dense.rows_finish_specs, ctx, onName);
    try custom.visitSpecs(&dense.stq_embed_specs, ctx, onName);
    try custom.visitSpecs(&dense.rows_simd_specs, ctx, onName);
    try custom.visitSpecs(&rg.rg_simd_specs, ctx, onName);
    try custom.visitSpecs(&rg.fz_simd_specs, ctx, onName);
    try custom.visitSpecs(&dense.gemm_nax_specs, ctx, onName);
    try custom.visitSpecs(&dense.rows_nax_specs, ctx, onName);
    try custom.visitSpecs(&rg.fz_nax_specs, ctx, onName);
}

pub fn gemmNaxSpecs() []const KernelSpec {
    return &dense.gemm_nax_specs;
}

pub fn emitUnit(out: *std.ArrayList(u8), a: std.mem.Allocator, unit_name: []const u8) !bool {
    const sh = custom.parseShardUnit(unit_name);
    if (std.mem.eql(u8, sh.base, "trellis_simd")) {
        try custom.emitSpecListsSharded(out, a, false, &.{ &moe.static_simd_specs, &moe.single_simd_specs }, .by_inst, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "trellis_rows_simd")) {
        try custom.emitSpecListsSharded(out, a, false, &.{ &dense.rows_finish_specs, &dense.stq_embed_specs, &dense.rows_simd_specs }, .by_inst, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "trellis_rg_simd")) {
        try custom.emitSpecListsSharded(out, a, false, &.{&rg.rg_simd_specs}, .by_inst, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "trellis_fz_simd")) {
        try custom.emitSpecListsSharded(out, a, false, &.{&rg.fz_simd_specs}, .by_inst, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "trellis_gemm_nax")) {
        try custom.emitSpecListsSharded(out, a, true, &.{&dense.gemm_nax_specs}, .by_spec, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "trellis_rows_nax")) {
        try custom.emitSpecListsSharded(out, a, true, &.{&dense.rows_nax_specs}, .by_inst, sh.idx, sh.count);
        return true;
    }
    if (std.mem.eql(u8, sh.base, "trellis_fz_nax")) {
        try custom.emitSpecListsSharded(out, a, true, &.{&rg.fz_nax_specs}, .by_inst, sh.idx, sh.count);
        return true;
    }
    return false;
}

/// Emits a standalone `.metal` slice for a single EXL3 kernel host name (fast AIR forensics).
pub fn emitSingleKernel(out: *std.ArrayList(u8), a: std.mem.Allocator, target_fname: []const u8) !bool {
    const all_lists = [_][]const KernelSpec{
        &moe.static_simd_specs,
        &moe.single_simd_specs,
        &dense.rows_finish_specs,
        &dense.stq_embed_specs,
        &dense.rows_simd_specs,
        &rg.rg_simd_specs,
        &rg.fz_simd_specs,
        &dense.gemm_nax_specs,
        &dense.rows_nax_specs,
        &rg.fz_nax_specs,
    };
    return custom.emitSingleKernelFromLists(out, a, &all_lists, target_fname);
}

test "adaptive trunk columns specialize each rank within the resident pitch" {
    const name = "sushi_trellis_trunk_columns_nax_spec1_w15_t37f72431";
    const base_name = "sushi_trellis_trunk_dense_nax_spec1_w15_t37f72431";
    const inputs = [_]RuntimeInput{.{ .name = "trellis", .dtype = .uint16 }};
    var args = [_]RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 1024 } },
        .{ .name = "OT_STRIDE", .value = .{ .int = 128 } },
        .{ .name = "OT_LO", .value = .{ .int = 0 } },
    };
    var tp1: Resolved = .{};
    var first: Resolved = .{};
    var second: Resolved = .{};
    try std.testing.expect(resolve(base_name, &inputs, &.{.float16}, args[0..3], &tp1));
    try std.testing.expect(resolve(name, &inputs, &.{.float16}, &args, &first));
    try std.testing.expectEqualStrings(tp1.fnName(), first.fnName());
    try std.testing.expect(!std.mem.eql(u8, tp1.hashKey(), first.hashKey()));
    args[4].value.int = 64;
    try std.testing.expect(resolve(name, &inputs, &.{.float16}, &args, &second));
    try std.testing.expectEqualStrings(tp1.fnName(), second.fnName());
    try std.testing.expect(!std.mem.eql(u8, first.hashKey(), second.hashKey()));
    args[4].value.int += 1;
    try std.testing.expect(!resolve(name, &inputs, &.{.float16}, &args, &second));
}

test "exl3 one-row NAX: doubled output tiles resolve a different split kernel" {
    const testing = std.testing;
    const inputs = [_]RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
    };
    var args = [_]RuntimeTarg{
        .{ .name = "TGRP", .value = .{ .int = 4 } },
        .{ .name = "CHUNK", .value = .{ .int = 256 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KPH", .value = .{ .int = 1 } },
        .{ .name = "UNR", .value = .{ .int = 2 } },
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 1280 } },
        .{ .name = "ODIM", .value = .{ .int = 8192 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "GROUPS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 5 } },
        .{ .name = "FOLD", .value = .{ .int = 0 } },
        .{ .name = "R32", .value = .{ .int = 1 } },
        .{ .name = "SW", .value = .{ .int = 1 } },
        .{ .name = "SB1", .value = .{ .int = 8192 } },
        .{ .name = "SB2", .value = .{ .int = 8192 } },
        .{ .name = "SB3", .value = .{ .int = 8192 } },
    };
    const name = "sushi_trellis_rows_nax_alpha";
    const out = &.{.float32};
    var normal: Resolved = .{};
    var wide: Resolved = .{};
    try testing.expect(resolve(name, &inputs, out, &args, &normal));
    args[0].value.int = 8;
    try testing.expect(resolve(name, &inputs, out, &args, &wide));
    try testing.expect(!std.mem.eql(u8, normal.fnName(), wide.fnName()));
    args[1].value.int = 640;
    try testing.expect(!resolve(name, &inputs, out, &args, &wide));

    const dyn = "sushi_trellis_rows_nax_dyn_alpha";
    var dynamic: Resolved = .{};
    args[1].value.int = 256;
    args[8].value.int = 8;
    try testing.expect(!resolve(dyn, &inputs, out, &args, &dynamic));
    args[0].value.int = 4;
    try testing.expect(resolve(dyn, &inputs, out, &args, &dynamic));
    try testing.expect(!resolve(dyn, &inputs, &.{.bfloat16}, &args, &dynamic));
    args[7].value.int = 8193;
    try testing.expect(!resolve(dyn, &inputs, out, &args, &dynamic));
    args[7].value.int = 8192;
    args[10].value.int = 1;
    args[11].value.int = 1;
    try testing.expect(resolve(dyn, &inputs, &.{.bfloat16}, &args, &dynamic));
}

test "exl3 PR 3A resolvers: rows_smat, BF16 counted (SB1..SB3), and pure-SIMD shared_trellis Part-B" {
    const testing = std.testing;
    const rows_ins = [_]RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
    };
    // 1. sushi_trellis_rows_smat: ROW_CAP=8 for rows 1..8, ROW_CAP=16 for rows 9..16, rejects TGRP != 4.
    var smat_args = [_]RuntimeTarg{
        .{ .name = "TGRP", .value = .{ .int = 4 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KPH", .value = .{ .int = 1 } },
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 2560 } },
        .{ .name = "ODIM", .value = .{ .int = 16384 } },
        .{ .name = "ROWS", .value = .{ .int = 8 } },
        .{ .name = "GROUPS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 5 } },
        .{ .name = "CHUNK", .value = .{ .int = 512 } },
        .{ .name = "FOLD", .value = .{ .int = 0 } },
        .{ .name = "SB1", .value = .{ .int = 10240 } },
        .{ .name = "SB2", .value = .{ .int = 16384 } },
        .{ .name = "SB3", .value = .{ .int = 16384 } },
    };
    var r8: Resolved = .{};
    var r16: Resolved = .{};
    try testing.expect(resolve("sushi_trellis_rows_smat_spec1_w15_t37f72431", &rows_ins, &.{.float32}, &smat_args, &r8));
    smat_args[6].value.int = 16;
    smat_args[9].value.int = 256;
    try testing.expect(resolve("sushi_trellis_rows_smat_spec1_w15_t37f72431", &rows_ins, &.{.float32}, &smat_args, &r16));
    try testing.expect(!std.mem.eql(u8, r8.fnName(), r16.fnName()));
    smat_args[0].value.int = 2;
    try testing.expect(!resolve("sushi_trellis_rows_smat_spec1_w15_t37f72431", &rows_ins, &.{.float32}, &smat_args, &r16));

    // 1b. NAX KPH=2 selects 4KB ROW_CAP=8 iff rows <= 8 and rows * chunk <= 2048; wider chunks stay on ROW_CAP=16.
    var k2_args = [_]RuntimeTarg{
        .{ .name = "TGRP", .value = .{ .int = 4 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KPH", .value = .{ .int = 2 } },
        .{ .name = "UNR", .value = .{ .int = 2 } },
        .{ .name = "R32", .value = .{ .int = 1 } },
        .{ .name = "SW", .value = .{ .int = 1 } },
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 2560 } },
        .{ .name = "ODIM", .value = .{ .int = 16384 } },
        .{ .name = "ROWS", .value = .{ .int = 16 } },
        .{ .name = "GROUPS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "CHUNK", .value = .{ .int = 256 } },
        .{ .name = "FOLD", .value = .{ .int = 1 } },
        .{ .name = "SB1", .value = .{ .int = 16384 } },
        .{ .name = "SB2", .value = .{ .int = 16384 } },
        .{ .name = "SB3", .value = .{ .int = 16384 } },
    };
    var k2_cap16: Resolved = .{};
    var k2_fit8: Resolved = .{};
    var k2_over384: Resolved = .{};
    var k2_over512: Resolved = .{};
    try testing.expect(resolve("sushi_trellis_rows_nax_spec1_w15_t37f72431", &rows_ins, &.{.bfloat16}, &k2_args, &k2_cap16));
    k2_args[9].value.int = 8; // rows=8, chunk=256 -> 2048 <= 2048 -> ROW_CAP=8
    try testing.expect(resolve("sushi_trellis_rows_nax_spec1_w15_t37f72431", &rows_ins, &.{.bfloat16}, &k2_args, &k2_fit8));
    try testing.expect(!std.mem.eql(u8, k2_fit8.fnName(), k2_cap16.fnName()));
    k2_args[12].value.int = 384; // rows=8, chunk=384 -> 3072 > 2048 -> ROW_CAP=16
    try testing.expect(resolve("sushi_trellis_rows_nax_spec1_w15_t37f72431", &rows_ins, &.{.bfloat16}, &k2_args, &k2_over384));
    try testing.expectEqualStrings(k2_cap16.fnName(), k2_over384.fnName());
    k2_args[8].value.int = 248320; // 2560->248320, rows=8, chunk=512 -> 4096 > 2048 -> ROW_CAP=16
    k2_args[12].value.int = 512;
    k2_args[14].value.int = 248320;
    k2_args[15].value.int = 248320;
    k2_args[16].value.int = 248320;
    try testing.expect(resolve("sushi_trellis_rows_nax_spec1_w15_t37f72431", &rows_ins, &.{.bfloat16}, &k2_args, &k2_over512));
    try testing.expectEqualStrings(k2_cap16.fnName(), k2_over512.fnName());

    // 2. BF16 counted (stored) resolves across all 3 arms (scalar SIMD, smat, NAX), rejects BF16 x -> F32 fin.
    const cnt_outs_bf = [_]Dtype{ .float32, .bfloat16, .uint32 };
    const cnt_outs_f32 = [_]Dtype{ .float32, .float32, .uint32 };
    smat_args[0].value.int = 4;
    smat_args[6].value.int = 3;
    smat_args[9].value.int = 512;
    var r_cnt: Resolved = .{};
    try testing.expect(resolve("sushi_trellis_rows_smat_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_bf, &smat_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_smat_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &smat_args, &r_cnt));

    var nax_cnt_args = [_]RuntimeTarg{
        .{ .name = "TGRP", .value = .{ .int = 4 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KPH", .value = .{ .int = 1 } },
        .{ .name = "UNR", .value = .{ .int = 2 } },
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 2560 } },
        .{ .name = "ODIM", .value = .{ .int = 16384 } },
        .{ .name = "ROWS", .value = .{ .int = 2 } },
        .{ .name = "GROUPS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 5 } },
        .{ .name = "CHUNK", .value = .{ .int = 512 } },
        .{ .name = "FOLD", .value = .{ .int = 0 } },
        .{ .name = "R32", .value = .{ .int = 1 } },
        .{ .name = "SW", .value = .{ .int = 1 } },
        .{ .name = "SB1", .value = .{ .int = 10240 } },
        .{ .name = "SB2", .value = .{ .int = 16384 } },
        .{ .name = "SB3", .value = .{ .int = 16384 } },
    };
    try testing.expect(resolve("sushi_trellis_rows_nax_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_bf, &nax_cnt_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_nax_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &nax_cnt_args, &r_cnt));

    var simd_cnt_args = [_]RuntimeTarg{
        .{ .name = "TGRP", .value = .{ .int = 1 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KPH", .value = .{ .int = 4 } },
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 2560 } },
        .{ .name = "ODIM", .value = .{ .int = 16384 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "GROUPS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 5 } },
        .{ .name = "CHUNK", .value = .{ .int = 512 } },
        .{ .name = "FOLD", .value = .{ .int = 0 } },
        .{ .name = "SB1", .value = .{ .int = 10240 } },
        .{ .name = "SB2", .value = .{ .int = 16384 } },
        .{ .name = "SB3", .value = .{ .int = 16384 } },
    };
    try testing.expect(resolve("sushi_trellis_rows_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_bf, &simd_cnt_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &simd_cnt_args, &r_cnt));

    // 2b. Direct BF16-in -> unrounded F32-out counted (`OutT = .float32, X = .bfloat16, FIN = .float32, ROWS <= 4`)
    //     resolves across all 3 arms (SMAT, NAX, SIMD) and rejects F32 X, BF16 FIN, or ROWS > 4.
    const rows_ins_f32 = [_]RuntimeInput{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
    };
    smat_args[1].value.dtype = .float32;
    try testing.expect(resolve("sushi_trellis_rows_smat_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &smat_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_smat_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_bf, &smat_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_smat_thru_counted_spec1_w15_t37f72431", &rows_ins_f32, &cnt_outs_f32, &smat_args, &r_cnt));
    nax_cnt_args[1].value.dtype = .float32;
    try testing.expect(resolve("sushi_trellis_rows_nax_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &nax_cnt_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_nax_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_bf, &nax_cnt_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_nax_thru_counted_spec1_w15_t37f72431", &rows_ins_f32, &cnt_outs_f32, &nax_cnt_args, &r_cnt));
    nax_cnt_args[7].value.int = 5;
    try testing.expect(!resolve("sushi_trellis_rows_nax_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &nax_cnt_args, &r_cnt));
    simd_cnt_args[1].value.dtype = .float32;
    try testing.expect(resolve("sushi_trellis_rows_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_f32, &simd_cnt_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_thru_counted_spec1_w15_t37f72431", &rows_ins, &cnt_outs_bf, &simd_cnt_args, &r_cnt));
    try testing.expect(!resolve("sushi_trellis_rows_thru_counted_spec1_w15_t37f72431", &rows_ins_f32, &cnt_outs_f32, &simd_cnt_args, &r_cnt));

    // 3. Pure-SIMD shared_trellis Part-B (`_tr_simd_`) resolves distinct non-NAX specs from NAX `_tr_`.
    const tr_ins = [_]RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "suhg", .dtype = .float16 },
        .{ .name = "suhu", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "s_x", .dtype = .bfloat16 },
        .{ .name = "s_trellis", .dtype = .uint16 },
        .{ .name = "s_suh", .dtype = .float16 },
        .{ .name = "s_svh", .dtype = .float16 },
    };
    const tr_outs = [_]Dtype{ .float32, .float32, .float32 };
    var tr_args = [_]RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 44 } },
        .{ .name = "IDIM", .value = .{ .int = 2560 } },
        .{ .name = "ODIM", .value = .{ .int = 640 } },
        .{ .name = "TOPK", .value = .{ .int = 10 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "FZ_AX", .value = .{ .int = 20 } },
        .{ .name = "FZ_AY", .value = .{ .int = 40 } },
        .{ .name = "FZ_BX", .value = .{ .int = 10 } },
        .{ .name = "FZ_BY", .value = .{ .int = 20 } },
        .{ .name = "FZ_NA", .value = .{ .int = 800 } },
        .{ .name = "FZ_NB", .value = .{ .int = 200 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        .{ .name = "S_IDIM", .value = .{ .int = 2560 } },
        .{ .name = "S_ODIM", .value = .{ .int = 1280 } },
        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
        .{ .name = "S_KPH", .value = .{ .int = 1 } },
        .{ .name = "S_NSPLIT", .value = .{ .int = 20 } },
        .{ .name = "S_CHUNK", .value = .{ .int = 128 } },
        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
        .{ .name = "S_NHW", .value = .{ .int = 80 } },
        .{ .name = "S_SB1", .value = .{ .int = 640 } },
        .{ .name = "S_SB2", .value = .{ .int = 1280 } },
        .{ .name = "S_SB3", .value = .{ .int = 1280 } },
        .{ .name = "S_UNR", .value = .{ .int = 1 } },
        .{ .name = "S_R32", .value = .{ .int = 0 } },
        .{ .name = "S_SW", .value = .{ .int = 0 } },
    };
    var r_tr_simd: Resolved = .{};
    var r_tr_nax: Resolved = .{};
    try testing.expect(resolve("sushi_gated_fold_pair_mcg_w15_tr_simd_spec1_w15_n80_80_t37f72431", &tr_ins, &tr_outs, &tr_args, &r_tr_simd));
    tr_args[27].value.int = 2; // NAX `_tr_` requires S_UNR=2 (metallib_trellis.zig:638).
    try testing.expect(resolve("sushi_gated_fold_pair_mcg_w15_tr_spec1_w15_n80_80_t37f72431", &tr_ins, &tr_outs, &tr_args, &r_tr_nax));
    try testing.expect(!std.mem.eql(u8, r_tr_simd.fnName(), r_tr_nax.fnName()));
    try testing.expect(std.mem.indexOf(u8, r_tr_simd.fnName(), "_tr_simd") != null);
}

test "exl3 metallib contract: rowsGeometry, countedKernelFits, dynRowsFits, and ropeFits resolve across profiles and codebooks" {
    const testing = std.testing;
    const pol = trellis_mod.policy;
    const dev = trellis_mod.device;
    const pr = trellis_mod.project_rows;
    const MlxDt = @TypeOf(@as(pr.RowsLaunch, undefined).out_dt);

    const toMlxDt = struct {
        fn f(dt: Dtype) MlxDt {
            return switch (dt) {
                .float16 => .float16,
                .bfloat16 => .bfloat16,
                .float32 => .float32,
                else => unreachable,
            };
        }
    }.f;

    const buildArgs = struct {
        fn f(
            buf: *[24]RuntimeTarg,
            in_dim: c_int,
            out_dim: c_int,
            rows: c_int,
            groups: c_int,
            n: c_int,
            g: pol.RowsGeom,
            out_t: Dtype,
            fold: bool,
        ) []const RuntimeTarg {
            var k: usize = 0;
            buf[k] = .{ .name = "OutT", .value = .{ .dtype = out_t } };
            k += 1;
            buf[k] = .{ .name = "IDIM", .value = .{ .int = in_dim } };
            k += 1;
            buf[k] = .{ .name = "ODIM", .value = .{ .int = out_dim } };
            k += 1;
            buf[k] = .{ .name = "ROWS", .value = .{ .int = rows } };
            k += 1;
            buf[k] = .{ .name = "GROUPS", .value = .{ .int = groups } };
            k += 1;
            buf[k] = .{ .name = "TGRP", .value = .{ .int = g.tgrp } };
            k += 1;
            buf[k] = .{ .name = "KPH", .value = .{ .int = g.kph } };
            k += 1;
            buf[k] = .{ .name = "NSPLIT", .value = .{ .int = g.nsplit } };
            k += 1;
            buf[k] = .{ .name = "CHUNK", .value = .{ .int = g.chunk } };
            k += 1;
            buf[k] = .{ .name = "FOLD", .value = .{ .int = @intFromBool(fold) } };
            k += 1;
            buf[k] = .{ .name = "NHW", .value = .{ .int = n } };
            k += 1;
            if (g.nax) {
                buf[k] = .{ .name = "UNR", .value = .{ .int = g.unr } };
                k += 1;
                buf[k] = .{ .name = "R32", .value = .{ .int = @intFromBool(g.r32) } };
                k += 1;
                buf[k] = .{ .name = "SW", .value = .{ .int = @intFromBool(g.sw) } };
                k += 1;
            }
            buf[k] = .{ .name = "SB1", .value = .{ .int = out_dim } };
            k += 1;
            buf[k] = .{ .name = "SB2", .value = .{ .int = out_dim } };
            k += 1;
            buf[k] = .{ .name = "SB3", .value = .{ .int = out_dim } };
            k += 1;
            return buf[0..k];
        }
    }.f;

    const Shape = struct { in_dim: c_int, out_dim: c_int, groups: c_int, n: c_int };
    const extra_shapes = [_]Shape{
        .{ .in_dim = 2560, .out_dim = 1280, .groups = 1, .n = 80 },
        .{ .in_dim = 640, .out_dim = 2560, .groups = 1, .n = 80 },
        .{ .in_dim = 2048, .out_dim = 1024, .groups = 1, .n = 80 },
        .{ .in_dim = 512, .out_dim = 2048, .groups = 1, .n = 80 },
        .{ .in_dim = 128, .out_dim = 128, .groups = 1, .n = 64 },
        .{ .in_dim = 256, .out_dim = 256, .groups = 1, .n = 64 },
        .{ .in_dim = 5120, .out_dim = 129280, .groups = 1, .n = 96 },
        .{ .in_dim = 3072, .out_dim = 120832, .groups = 1, .n = 96 },
        // Grouped direct-BF16 counted banks (`[G, rows, in] -> [G, rows, out]`, e.g. a grouped output-LoRA `wo_a`).
        .{ .in_dim = 4096, .out_dim = 1024, .groups = 4, .n = 80 },
        .{ .in_dim = 4096, .out_dim = 1024, .groups = 2, .n = 80 },
        .{ .in_dim = 256, .out_dim = 256, .groups = 4, .n = 64 },
    };
    var shape_buf: [pol.NAX_TUNED.len + pol.NAX_ULTRA_K5.len + pol.NAX_ULTRA_K6.len + pol.SIMD_TUNED.len + pol.SIMD_SCALAR_TUNED.len + extra_shapes.len]Shape = undefined;
    var n_shapes: usize = 0;
    for (pol.NAX_TUNED) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 80 };
        n_shapes += 1;
    }
    for (pol.NAX_ULTRA_K5) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 80 };
        n_shapes += 1;
    }
    for (pol.NAX_ULTRA_K6) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 96 };
        n_shapes += 1;
    }
    for (pol.SIMD_TUNED) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 80 };
        n_shapes += 1;
    }
    for (pol.SIMD_SCALAR_TUNED) |t| {
        shape_buf[n_shapes] = .{ .in_dim = t.in_dim, .out_dim = t.out_dim, .groups = t.groups, .n = 96 };
        n_shapes += 1;
    }
    for (extra_shapes) |sh| {
        shape_buf[n_shapes] = sh;
        n_shapes += 1;
    }

    const ok_os: dev.Os = .{ .major = 26, .minor = 4 };
    const profiles = [_]dev.Profile{
        dev.Profile.from("applegpu_g17s", ok_os, false),
        dev.Profile.from("applegpu_g17d", ok_os, false),
        dev.Profile.from("applegpu_g16s", ok_os, false),
        dev.Profile.from("applegpu_g13c", ok_os, false),
    };
    const codecs = [_]struct { cb: format.Codebook, suffix: []const u8 }{
        .{ .cb = .spec1, .suffix = "spec1_w15_t37f72431" },
        .{ .cb = .pair1, .suffix = "pair1" },
    };
    const dt_pairs = [_]struct { in_dt: Dtype, out_dt: Dtype }{
        .{ .in_dt = .bfloat16, .out_dt = .bfloat16 },
        .{ .in_dt = .float16, .out_dt = .float16 },
        .{ .in_dt = .float32, .out_dt = .float32 },
        .{ .in_dt = .bfloat16, .out_dt = .float32 },
    };

    var name_buf: [128]u8 = undefined;
    var args_buf: [24]RuntimeTarg = undefined;
    var res: Resolved = .{};
    var grouped_counted: usize = 0;

    for (profiles) |prof| {
        for (shape_buf[0..n_shapes]) |sh| {
            for ([_]?bool{ null, false, true }) |smat_force| {
                for ([_]c_int{ 1, 2, 4, 5, 8, 9, 16 }) |rows| {
                    const mode: pol.RowsMode = .{ .exact = true, .wide = true, .lm_head_nax = rows > pol.PROJECT_ROWS_MAX };
                    const g = pol.rowsGeometry(sh.in_dim, sh.out_dim, rows, sh.groups, sh.n, mode, prof, null, null, .{ .smat_force = smat_force });
                    if (rows > pol.geomRowsMax(g)) continue;
                    const fold = pol.rowsFolds(g);
                    const arm_prefix: []const u8 = if (g.nax) "sushi_trellis_rows_nax" else if (g.smat) "sushi_trellis_rows_smat" else "sushi_trellis_rows";

                    // 1. Plain dense rows (scalar + pair1) across all (in_dt, out_dt) pairs, including folded out_f32 cast.
                    //    PAIR1 rates span 24..64 (`format.pair1Pair`), so resolve PAIR1 at `n = 64` using its own geometry.
                    for (codecs) |cd| {
                        const n_cd: c_int = if (cd.cb == .pair1 and format.pair1Pair(.{ .n = @intCast(sh.n) }) == null) 64 else sh.n;
                        const g_cd = if (n_cd == sh.n) g else pol.rowsGeometry(sh.in_dim, sh.out_dim, rows, sh.groups, n_cd, mode, prof, null, null, .{ .smat_force = smat_force });
                        if (rows > pol.geomRowsMax(g_cd)) continue;
                        const fold_cd = pol.rowsFolds(g_cd);
                        const pfx_cd: []const u8 = if (g_cd.nax) "sushi_trellis_rows_nax" else if (g_cd.smat) "sushi_trellis_rows_smat" else "sushi_trellis_rows";
                        const kname = try std.fmt.bufPrint(&name_buf, "{s}_{s}", .{ pfx_cd, cd.suffix });
                        for (dt_pairs) |dp| {
                            const x_dt = if (fold_cd and dp.in_dt != dp.out_dt) dp.out_dt else dp.in_dt;
                            const out_t = if (fold_cd) dp.out_dt else x_dt;
                            const y_dt: Dtype = if (fold_cd) dp.out_dt else .float32;
                            const ins = [_]RuntimeInput{
                                .{ .name = "x", .dtype = x_dt },
                                .{ .name = "trellis", .dtype = .uint16 },
                                .{ .name = "suh", .dtype = .float16 },
                                .{ .name = "svh", .dtype = .float16 },
                            };
                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, sh.groups, n_cd, g_cd, out_t, fold_cd);
                            try testing.expect(resolve(kname, &ins, &.{y_dt}, targs, &res));
                        }
                    }

                    // 2. Through-bf16 launch (scalar) across rows=1..16 (including off-NAX SMAT rows 1..8).
                    {
                        const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_spec1_w15_t37f72431", .{arm_prefix});
                        const ins = [_]RuntimeInput{
                            .{ .name = "x", .dtype = .float32 },
                            .{ .name = "trellis", .dtype = .uint16 },
                            .{ .name = "suh", .dtype = .float16 },
                            .{ .name = "svh", .dtype = .float16 },
                        };
                        const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, sh.groups, sh.n, g, .bfloat16, fold);
                        try testing.expect(resolve(kname, &ins, &.{.float32}, targs, &res));
                    }

                    // 3. Pending launch (scalar, groups==1) across rows=1..16 (including off-NAX SMAT rows 1..8).
                    if (sh.groups == 1) {
                        const kname = try std.fmt.bufPrint(&name_buf, "{s}_pend_spec1_w15_t37f72431", .{arm_prefix});
                        const pend_dts: []const Dtype = if (g.smat) &.{.bfloat16} else &.{ .bfloat16, .float16, .float32 };
                        for (pend_dts) |dt| {
                            const ins = [_]RuntimeInput{
                                .{ .name = "x", .dtype = .float32 },
                                .{ .name = "trellis", .dtype = .uint16 },
                                .{ .name = "suh", .dtype = .float16 },
                                .{ .name = "svh", .dtype = .float16 },
                                .{ .name = "xsvh", .dtype = .float16 },
                            };
                            const base_args = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 1, sh.n, g, dt, fold);
                            var k = base_args.len;
                            args_buf[k] = .{ .name = "XSPLIT", .value = .{ .int = 4 } };
                            k += 1;
                            args_buf[k] = .{ .name = "XODIM", .value = .{ .int = sh.in_dim } };
                            k += 1;
                            args_buf[k] = .{ .name = "XT", .value = .{ .dtype = dt } };
                            k += 1;
                            const y_dt: Dtype = if (fold) dt else .float32;
                            try testing.expect(resolve(kname, &ins, &.{y_dt}, args_buf[0..k], &res));
                        }
                    }

                    // 4. Dynamic rows (`dynRowsFits` -> `rows_{nax,smat}_dyn_scalar`): every admitted case resolves,
                    //    while F32 input, folded BF16->F32, and `.pair1` are rejected.
                    for (codecs) |cd| {
                        for (dt_pairs) |dp| {
                            const l: pr.RowsLaunch = .{
                                .in_dim = sh.in_dim,
                                .out_dim = sh.out_dim,
                                .rows = rows,
                                .groups = sh.groups,
                                .n = @intCast(sh.n),
                                .in_dt = if (dp.in_dt == dp.out_dt) null else toMlxDt(dp.in_dt),
                                .out_dt = toMlxDt(dp.out_dt),
                            };
                            const fits = pr.dynRowsFits(l, g, cd.cb);
                            if (cd.cb == .pair1 or dp.in_dt == .float32 or (fold and dp.out_dt == .float32)) {
                                try testing.expect(!fits);
                            }
                            if (fits) {
                                const dcap: c_int = if (rows <= 8) 8 else pol.ROWS_NAX_BF16_MAX;
                                var dg = g;
                                dg.chunk = pol.rowsChunk(sh.in_dim, dcap, g.nsplit);
                                const kname = try std.fmt.bufPrint(&name_buf, "{s}_dyn_{s}", .{ arm_prefix, cd.suffix });
                                const ins = [_]RuntimeInput{
                                    .{ .name = "x", .dtype = dp.in_dt },
                                    .{ .name = "trellis", .dtype = .uint16 },
                                    .{ .name = "suh", .dtype = .float16 },
                                    .{ .name = "svh", .dtype = .float16 },
                                };
                                const out_t = if (fold) dp.out_dt else dp.in_dt;
                                const y_dt: Dtype = if (fold) dp.out_dt else .float32;
                                const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, dcap, sh.groups, sh.n, dg, out_t, fold);
                                try testing.expect(resolve(kname, &ins, &.{y_dt}, targs, &res));
                            }
                        }
                    }

                    // 5. Counted launches (`countedKernelFits` -> `_thru_counted`, `_rms`, `_pair`): every admitted case resolves,
                    //    while SMAT thru/normed/pair, direct BF16 rows 5..8, NAX UNR=1, and `.pair1` are rejected; a grouped
                    //    bank (`groups > 1`) is admitted for direct BF16 `.stored` / `.f32_out` only and resolves at its `GROUPS`.
                    {
                        const CountedCase = struct { kind: pr.CountedKind, thru: bool, in_dt: Dtype, out_dt: Dtype };
                        const c_cases = [_]CountedCase{
                            .{ .kind = .thru, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .stored, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .normed, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .pair, .thru = true, .in_dt = .float32, .out_dt = .float32 },
                            .{ .kind = .stored, .thru = false, .in_dt = .bfloat16, .out_dt = .bfloat16 },
                            .{ .kind = .f32_out, .thru = false, .in_dt = .bfloat16, .out_dt = .float32 },
                        };
                        for (codecs) |cd| {
                            for (c_cases) |cc| {
                                const l: pr.RowsLaunch = .{
                                    .in_dim = sh.in_dim,
                                    .out_dim = sh.out_dim,
                                    .rows = rows,
                                    .groups = sh.groups,
                                    .n = @intCast(sh.n),
                                    .in_dt = if (cc.in_dt == cc.out_dt) null else toMlxDt(cc.in_dt),
                                    .out_dt = toMlxDt(cc.out_dt),
                                    .thru = cc.thru,
                                };
                                const fits = pr.countedKernelFits(l, g, cc.kind, cd.cb);
                                if (cd.cb == .pair1) try testing.expect(!fits);
                                if (g.smat and cc.thru) try testing.expect(!fits);
                                if (sh.groups != 1 and cc.thru) try testing.expect(!fits);
                                if (!cc.thru and rows > pr.COUNTED_BF16_ROWS_MAX) try testing.expect(!fits);
                                if (g.nax) {
                                    var g_u1 = g;
                                    g_u1.unr = 1;
                                    try testing.expect(!pr.countedKernelFits(l, g_u1, cc.kind, cd.cb));
                                }
                                if (fits) {
                                    if (sh.groups != 1) grouped_counted += 1;
                                    const out_t: Dtype = if (cc.thru) .bfloat16 else cc.out_dt;
                                    const fin_dt: Dtype = if (cc.kind == .stored) .bfloat16 else .float32;
                                    const outs = [_]Dtype{ .float32, fin_dt, .uint32 };
                                    switch (cc.kind) {
                                        .thru, .stored, .f32_out => {
                                            const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_counted_{s}", .{ arm_prefix, cd.suffix });
                                            const ins = [_]RuntimeInput{
                                                .{ .name = "x", .dtype = cc.in_dt },
                                                .{ .name = "trellis", .dtype = .uint16 },
                                                .{ .name = "suh", .dtype = .float16 },
                                                .{ .name = "svh", .dtype = .float16 },
                                            };
                                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, sh.groups, sh.n, g, out_t, false);
                                            try testing.expect(resolve(kname, &ins, &outs, targs, &res));
                                        },
                                        .normed => {
                                            const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_counted_rms_{s}", .{ arm_prefix, cd.suffix });
                                            const ins = [_]RuntimeInput{
                                                .{ .name = "x", .dtype = .float32 },
                                                .{ .name = "trellis", .dtype = .uint16 },
                                                .{ .name = "suh", .dtype = .float16 },
                                                .{ .name = "svh", .dtype = .float16 },
                                                .{ .name = "w", .dtype = .bfloat16 },
                                                .{ .name = "eps", .dtype = .float32 },
                                            };
                                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 1, sh.n, g, out_t, false);
                                            try testing.expect(resolve(kname, &ins, &outs, targs, &res));
                                        },
                                        .pair => {
                                            const kname = try std.fmt.bufPrint(&name_buf, "{s}_thru_counted_pair_{s}", .{ arm_prefix, cd.suffix });
                                            const ins = [_]RuntimeInput{
                                                .{ .name = "x", .dtype = .float32 },
                                                .{ .name = "trellis", .dtype = .uint16 },
                                                .{ .name = "suh", .dtype = .float16 },
                                                .{ .name = "svh", .dtype = .float16 },
                                                .{ .name = "trellis2", .dtype = .uint16 },
                                                .{ .name = "suh2", .dtype = .float16 },
                                                .{ .name = "svh2", .dtype = .float16 },
                                            };
                                            const targs = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 2, sh.n, g, out_t, false);
                                            try testing.expect(resolve(kname, &ins, &outs, targs, &res));
                                        },
                                    }
                                }
                            }
                        }
                    }

                    // 6. Folded NAX tail-RoPE (`ropeKernelFits` -> `rows_nax_rope_{scalar,pair1}`) across all dtypes.
                    if (fold and g.nax and sh.groups == 1) {
                        for (codecs) |cd| {
                            const n_cd: c_int = if (cd.cb == .pair1 and format.pair1Pair(.{ .n = @intCast(sh.n) }) == null) 64 else sh.n;
                            const g_cd = if (n_cd == sh.n) g else pol.rowsGeometry(sh.in_dim, sh.out_dim, rows, 1, n_cd, mode, prof, null, null, .{ .smat_force = smat_force });
                            if (!pol.rowsFolds(g_cd) or !g_cd.nax) continue;
                            const kname = try std.fmt.bufPrint(&name_buf, "sushi_trellis_rows_nax_rope_{s}", .{cd.suffix});
                            for ([_]Dtype{ .bfloat16, .float16, .float32 }) |dt| {
                                const l_rp: pr.RowsLaunch = .{
                                    .in_dim = sh.in_dim,
                                    .out_dim = sh.out_dim,
                                    .rows = rows,
                                    .groups = 1,
                                    .n = @intCast(n_cd),
                                    .out_dt = toMlxDt(dt),
                                };
                                try testing.expect(pr.ropeKernelFits(l_rp, g_cd, cd.cb));
                                // Folded RoPE rejects mismatched input/output dtype and (pair1 + unr=1).
                                var l_mismatch = l_rp;
                                l_mismatch.in_dt = if (dt == .bfloat16) .float32 else .bfloat16;
                                try testing.expect(!pr.ropeKernelFits(l_mismatch, g_cd, cd.cb));
                                if (cd.cb == .pair1) {
                                    var g_u1 = g_cd;
                                    g_u1.unr = 1;
                                    try testing.expect(!pr.ropeKernelFits(l_rp, g_u1, .pair1));
                                }
                                const ins = [_]RuntimeInput{
                                    .{ .name = "x", .dtype = dt },
                                    .{ .name = "trellis", .dtype = .uint16 },
                                    .{ .name = "suh", .dtype = .float16 },
                                    .{ .name = "svh", .dtype = .float16 },
                                    .{ .name = "freqs", .dtype = .float32 },
                                    .{ .name = "pos", .dtype = .int32 },
                                };
                                const base_args = buildArgs(&args_buf, sh.in_dim, sh.out_dim, rows, 1, n_cd, g_cd, dt, true);
                                var k = base_args.len;
                                args_buf[k] = .{ .name = "HD", .value = .{ .int = 128 } };
                                k += 1;
                                args_buf[k] = .{ .name = "RD", .value = .{ .int = 64 } };
                                k += 1;
                                var base_res: Resolved = .{};
                                try testing.expect(resolve(kname, &ins, &.{dt}, args_buf[0..k], &base_res));
                                var col_name_buf: [96]u8 = undefined;
                                const col_kname = try std.fmt.bufPrint(&col_name_buf, "sushi_trellis_rows_nax_rope_columns_{s}", .{cd.suffix});
                                // Column variant requires both OT_STRIDE and OT_LO.
                                try testing.expect(!resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                const ot = @divExact(sh.out_dim, 16);
                                args_buf[k] = .{ .name = "OT_STRIDE", .value = .{ .int = ot * 4 } };
                                k += 1;
                                try testing.expect(!resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                args_buf[k] = .{ .name = "OT_LO", .value = .{ .int = 0 } };
                                k += 1;
                                var col0_res: Resolved = .{};
                                try testing.expect(resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &col0_res));
                                try testing.expectEqualStrings(base_res.fnName(), col0_res.fnName());
                                try testing.expect(!std.mem.eql(u8, base_res.hashKey(), col0_res.hashKey()));
                                args_buf[k - 1] = .{ .name = "OT_LO", .value = .{ .int = ot } };
                                try testing.expect(resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                try testing.expectEqualStrings(base_res.fnName(), res.fnName());
                                try testing.expect(!std.mem.eql(u8, base_res.hashKey(), res.hashKey()));
                                try testing.expect(!std.mem.eql(u8, col0_res.hashKey(), res.hashKey()));
                                // Out-of-bounds OT_LO (> OT_STRIDE - ODIM/16) must be rejected by fc_filter.
                                args_buf[k - 1] = .{ .name = "OT_LO", .value = .{ .int = ot * 3 + 1 } };
                                try testing.expect(!resolve(col_kname, &ins, &.{dt}, args_buf[0..k], &res));
                                // Defensive guard: column-sliced rope rejects non-folded SMAT geometry.
                                var l_col = l_rp;
                                l_col.ot_stride = ot * 4;
                                l_col.ot_lo = ot;
                                const g_smat_rope: pol.RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 2, .chunk = 256, .smat = true };
                                try testing.expect(!pr.ropeKernelFits(l_col, g_smat_rope, cd.cb));
                            }
                        }
                    }
                }
            }
        }
    }

    // Synthetic invalid-shape edge guards for `countedKernelFits` (`out_dim <= 0`, non-32-aligned `chunk`).
    try testing.expect(grouped_counted > 0);
    const g_smat_ok: pol.RowsGeom = .{ .tgrp = 4, .kph = 1, .nsplit = 5, .chunk = 512, .smat = true };
    const l_bf_ok: pr.RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 2, .groups = 1, .n = 80, .out_dt = .bfloat16 };
    try testing.expect(pr.countedKernelFits(l_bf_ok, g_smat_ok, .stored, .spec1));
    var l_bad_odim = l_bf_ok;
    l_bad_odim.out_dim = 0;
    try testing.expect(!pr.countedKernelFits(l_bad_odim, g_smat_ok, .stored, .spec1));
    var g_bad_chunk = g_smat_ok;
    g_bad_chunk.chunk = 16;
    try testing.expect(!pr.countedKernelFits(l_bf_ok, g_bad_chunk, .stored, .spec1));
    // Grouped banks: direct BF16 `.stored` / `.f32_out` admitted at `groups = 4`; F32 through and `groups < 1` rejected.
    var l_grp = l_bf_ok;
    l_grp.groups = 4;
    try testing.expect(pr.countedKernelFits(l_grp, g_smat_ok, .stored, .spec1));
    var l_grp_f32 = l_grp;
    l_grp_f32.in_dt = .bfloat16;
    l_grp_f32.out_dt = .float32;
    try testing.expect(pr.countedKernelFits(l_grp_f32, g_smat_ok, .f32_out, .spec1));
    const g_simd_ok: pol.RowsGeom = .{ .tgrp = 2, .kph = 4, .nsplit = 5, .chunk = 512 };
    const l_grp_thru: pr.RowsLaunch = .{ .in_dim = 640, .out_dim = 2560, .rows = 2, .groups = 4, .n = 80, .out_dt = .float32, .thru = true };
    try testing.expect(!pr.countedKernelFits(l_grp_thru, g_simd_ok, .thru, .spec1));
    var l_grp_thru1 = l_grp_thru;
    l_grp_thru1.groups = 1;
    try testing.expect(pr.countedKernelFits(l_grp_thru1, g_simd_ok, .thru, .spec1));
    const g_simd42_ok: pol.RowsGeom = .{ .tgrp = 4, .kph = 2, .nsplit = 8, .chunk = 512 };
    const l_q4_bf: pr.RowsLaunch = .{ .in_dim = 4096, .out_dim = 2048, .rows = 2, .groups = 1, .n = 96, .out_dt = .bfloat16 };
    const l_q4_thru: pr.RowsLaunch = .{ .in_dim = 4096, .out_dim = 2048, .rows = 2, .groups = 1, .n = 96, .out_dt = .float32, .thru = true };
    try testing.expect(pr.countedKernelFits(l_q4_bf, g_simd42_ok, .stored, .spec1));
    var l_q4_f32 = l_q4_bf;
    l_q4_f32.in_dt = .bfloat16;
    l_q4_f32.out_dt = .float32;
    try testing.expect(pr.countedKernelFits(l_q4_f32, g_simd42_ok, .f32_out, .spec1));
    try testing.expect(pr.countedKernelFits(l_q4_thru, g_simd42_ok, .thru, .spec1));
    try testing.expect(pr.countedKernelFits(l_q4_thru, g_simd42_ok, .normed, .spec1));
    try testing.expect(pr.countedKernelFits(l_q4_thru, g_simd42_ok, .pair, .spec1));
    try testing.expect(!pr.countedKernelFits(l_q4_bf, .{ .tgrp = 4, .kph = 4, .nsplit = 8, .chunk = 512 }, .stored, .spec1));
    try testing.expect(!pr.countedKernelFits(l_q4_bf, .{ .tgrp = 2, .kph = 2, .nsplit = 8, .chunk = 512 }, .stored, .spec1));
    try testing.expect(!pr.countedKernelFits(l_q4_bf, .{ .tgrp = 4, .kph = 2, .nsplit = 1, .chunk = 2048 }, .stored, .spec1));
    var l_grp0 = l_grp;
    l_grp0.groups = 0;
    try testing.expect(!pr.countedKernelFits(l_grp0, g_smat_ok, .stored, .spec1));
}

test "adaptive dispatch keeps kernel handles distinct for every resident program" {
    try std.testing.expect(@intFromPtr(trellis_mod.project_rows.columnVariant(false).slots) != @intFromPtr(trellis_mod.project_rows.columnVariant(true).slots));
    var slots: [4]usize = undefined;
    inline for (.{ false, true }, 0..) |a, i| inline for (.{ false, true }, 0..) |b, j| {
        const v = trellis_mod.kernels.residentGemmVariant(a, b);
        const pos = i * 2 + j;
        slots[pos] = @intFromPtr(v.slots);
        try std.testing.expect(std.mem.indexOfScalar(usize, slots[0..pos], slots[pos]) == null);
    };
}

/// Resolve the runtime spelling against every IO/compile-time tuple emitted for
/// this program. ROW_CAP is synthesized by the resolver from the actual ROWS.
const AdaptiveDispatchCheck = struct {
    runtime: []const u8,

    fn pickFcDtype(spec: *const KernelSpec, pname: []const u8, prefer_f32: bool) Dtype {
        for (spec.params) |p| {
            if (!std.mem.eql(u8, p.name, pname)) continue;
            if (prefer_f32) {
                for (p.dtypes) |d| if (d == .float32) return .float32;
            }
            for (p.dtypes) |d| if (d == .bfloat16) return .bfloat16;
            if (p.dtypes.len > 0) return p.dtypes[0];
        }
        return .bfloat16;
    }

    fn tuple(self: AdaptiveDispatchCheck, spec: *const KernelSpec, vals: []const custom.CtVal, in: []const Dtype, out: []const Dtype, emitted: []const u8) !void {
        var inputs: [custom.max_inputs]RuntimeInput = undefined;
        for (in, spec.inputs, 0..) |dt, slot, i| {
            const rt_dt: Dtype = if (dt == .uint8 and slot.ty == .param)
                pickFcDtype(spec, slot.ty.param, false)
            else
                dt;
            inputs[i] = .{ .name = slot.name, .dtype = rt_dt, .scalar = slot.scalar };
        }
        var outs: [custom.max_outputs]Dtype = undefined;
        for (out, spec.outputs, 0..) |dt, slot, i| {
            outs[i] = if (dt == .uint8 and slot.ty == .param)
                pickFcDtype(spec, slot.ty.param, std.mem.eql(u8, slot.ty.param, "Y"))
            else
                dt;
        }
        var args: [64]RuntimeTarg = undefined;
        var len: usize = 0;
        var vi: usize = 0;
        var rows: i32 = 1;
        for (spec.params) |p| {
            if (p.kind.isVariant()) {
                const v = vals[vi];
                vi += 1;
                if (std.mem.eql(u8, p.name, "ROW_CAP")) {
                    rows = v.int;
                    continue;
                }
                if (p.kind == .io_dtype) continue;
                args[len] = .{ .name = p.name, .value = v };
            } else if (p.kind == .fc_io_dtype) {
                continue;
            } else if (p.kind == .fc_dtype) {
                args[len] = .{ .name = p.name, .value = .{ .dtype = pickFcDtype(spec, p.name, false) } };
            } else {
                const key = if (std.mem.startsWith(u8, p.name, "S_")) p.name[2..] else p.name;
                const fixture = std.StaticStringMap(i32).initComptime(.{
                    .{ "NHW", 64 },       .{ "IDIM", 256 },     .{ "ODIM", 256 }, .{ "CHUNK", 256 },
                    .{ "SB1", 256 },      .{ "SB2", 256 },      .{ "SB3", 256 },  .{ "NSPLIT", 2 },
                    .{ "OT_STRIDE", 32 }, .{ "IT_STRIDE", 32 }, .{ "OT_LO", 8 },  .{ "IT_LO", 0 },
                    .{ "FOLD", 0 },
                });
                const int: i32 = if (std.mem.eql(u8, key, "ROWS"))
                    rows
                else if (std.mem.eql(u8, key, "TGRP")) blk: {
                    const wide = rows == 1 and spec.nax and std.mem.startsWith(u8, spec.name, "sushi_trellis_rows");
                    break :blk if (wide) 8 else 4;
                } else fixture.get(key) orelse if (p.ints.len > 0) p.ints[0] else 1;
                args[len] = .{ .name = p.name, .value = .{ .int = int } };
            }
            len += 1;
        }
        var resolved: Resolved = .{};
        if (!resolve(self.runtime, inputs[0..in.len], outs[0..out.len], args[0..len], &resolved)) {
            std.debug.print("unresolved {s}, emitted function {s}\n", .{ self.runtime, emitted });
            return error.UnresolvedAdaptiveKernel;
        }
        try std.testing.expectEqualStrings(emitted, resolved.fnName());
    }

    fn check(spec_name: []const u8, runtime: []const u8) !void {
        for ([_][]const KernelSpec{ &dense.rows_simd_specs, &dense.rows_nax_specs, &dense.gemm_nax_specs, &rg.rg_simd_specs, &rg.fz_simd_specs, &rg.fz_nax_specs, &moe.static_simd_specs }) |specs| {
            for (specs) |*spec| if (std.mem.eql(u8, spec.name, spec_name)) {
                return custom.visitSpec(spec, AdaptiveDispatchCheck{ .runtime = runtime }, tuple);
            };
        }
        return error.MissingAdaptiveKernelSpec;
    }
};

test "adaptive runtime names resolve to their emitted metallib signatures" {
    @setEvalBranchQuota(200000);
    const check = AdaptiveDispatchCheck.check;
    inline for (.{ "", "_spec1_w15_t37f72431", "_pair1" }) |codec| {
        inline for (.{ false, true }) |nax| {
            const spec_base = if (nax) "sushi_trellis_rows_nax" else "sushi_trellis_rows";
            const rt_base = comptime trellis_mod.project_rows.columnVariant(nax).name;
            try check(spec_base, rt_base ++ codec);
        }
        inline for (.{ false, true }) |i8_act| inline for (.{ false, true }) |pm| {
            const spec_base = "sushi_trellis_k4_gemm_nax" ++ (if (i8_act) "_i8" else "") ++ (if (pm) "_tm" else "");
            const rt_base = comptime trellis_mod.kernels.residentGemmVariant(i8_act, pm).name;
            try check(spec_base, rt_base ++ codec);
        };
        inline for (.{
            .{ "sushi_trellis_rows_nax_rope", "sushi_trellis_rows_nax_rope_columns" },
            .{ "sushi_trellis_dense_row32_i8", "sushi_trellis_dense_row32_i8_columns" },
            .{ "sushi_trellis_dense_nax_i8", "sushi_trellis_dense_nax_i8_columns" },
            .{ "sushi_trellis_trunk_dense_nax", "sushi_trellis_trunk_columns_nax" },
        }) |pair|
            try check(pair[0], pair[1] ++ codec);
    }
    inline for (.{ "mid_swiglu", "mid_swiglu_i8", "fz_prefill_mid", "fz_prefill_mid_i8", "fz_prefill_mid_shared_i8" }) |arm| {
        try check("sushi_trellis_" ++ arm, "sushi_trellis_" ++ arm ++ "_resident");
    }
    try check("sushi_trellis_rg_mid", "sushi_trellis_rg_mid_clamp6_resident");
    inline for (.{ "", "_snax" }) |snax| {
        try check("sushi_trellis_fz_mid" ++ snax, "sushi_trellis_fz_mid_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_clamp6" ++ snax ++ "_resident");
    }
    inline for (.{ false, true }) |pair1| {
        const cb = if (pair1) "pair1_w16" else "spec1_w15";
        const digest = if (pair1) "" else "_t37f72431";
        inline for (.{ "pair", "down" }) |stage| {
            const rate = if (comptime std.mem.eql(u8, stage, "pair")) "_64x64" else "_64x0";
            inline for (.{ "", "_tm" }) |order| {
                inline for (.{ "", "_prepared" }) |prepared| inline for (.{ "", "_g2", "_g4" }) |group| {
                    if (prepared.len > 0 or group.len == 0) {
                        const base = "sushi_trellis_rg_" ++ stage ++ prepared;
                        const lr = comptime std.mem.eql(u8, stage, "pair") and std.mem.eql(u8, prepared, "_prepared") and std.mem.eql(u8, group, "_g2");
                        const lr_s: []const u8 = if (lr and lowRegPairG2()) "_lr" else "";
                        const spec = if (lr and lowRegPairG2()) base ++ group ++ "_lr" else base ++ group;
                        try check(spec, base ++ "_" ++ cb ++ group ++ digest ++ rate ++ order ++ "_resident");
                        if (lr_s.len > 0) try check(spec, base ++ "_" ++ cb ++ group ++ digest ++ rate ++ "_lr" ++ order ++ "_resident");
                    }
                };
                inline for (.{ "", "_snax" }) |snax| inline for (.{ "", "_g2", "_g4" }) |group| {
                    if (comptime snax.len == 0 and std.mem.eql(u8, group, "_g4")) continue;
                    const base = "sushi_trellis_fz_" ++ stage;
                    const lr = comptime std.mem.eql(u8, stage, "pair") and snax.len == 0 and std.mem.eql(u8, group, "_g2");
                    const spec = if (lr and lowRegPairG2()) base ++ group ++ "_lr" else base ++ group ++ snax;
                    const g_s = if (group.len == 0) "_g0" else group;
                    try check(spec, base ++ "_" ++ cb ++ digest ++ "_sspec1_w15_n64_t37f72431" ++ rate ++ g_s ++ snax ++ order ++ "_resident");
                    if (lr and lowRegPairG2()) try check(spec, base ++ "_" ++ cb ++ digest ++ "_sspec1_w15_n64_t37f72431" ++ rate ++ g_s ++ "_lr" ++ order ++ "_resident");
                };
            }
        }
    }
}

test "adaptive Studio half-input column launches resolve for partial and folded outputs" {
    const inputs = [_]RuntimeInput{
        .{ .name = "x", .dtype = .float16 },   .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "suh", .dtype = .float16 }, .{ .name = "svh", .dtype = .float16 },
    };
    const gpu = trellis_mod.device.Profile.from("applegpu_g17d", .{ .major = 26, .minor = 4 }, false);
    inline for (.{ 128, 256 }) |in| inline for (.{ 1, 6 }) |rows| inline for (.{ false, true }) |exact| {
        const g = trellis_mod.policy.rowsGeometry(in, 256, rows, 1, 64, .{ .exact = exact }, gpu, null, null, .{});
        const fold = trellis_mod.policy.rowsFolds(g);
        const ints = .{ in, 256, rows, 1, g.tgrp, g.kph, g.nsplit, g.chunk, @intFromBool(fold), 64, 256, 256, 256, 32, 16, g.unr, @intFromBool(g.r32), @intFromBool(g.sw) };
        var args: [ints.len + 1]RuntimeTarg = undefined;
        args[0] = .{ .name = "OutT", .value = .{ .dtype = .float16 } };
        inline for (.{ "IDIM", "ODIM", "ROWS", "GROUPS", "TGRP", "KPH", "NSPLIT", "CHUNK", "FOLD", "NHW", "SB1", "SB2", "SB3", "OT_STRIDE", "OT_LO", "UNR", "R32", "SW" }, ints, 1..) |name, value, idx|
            args[idx] = .{ .name = name, .value = .{ .int = value } };
        const live_args = args[0 .. args.len - @as(usize, if (g.nax) 0 else 3)];
        inline for (.{ "", "_spec1_w15_t37f72431" }) |codec| {
            const name = if (g.nax) "sushi_trellis_rows_nax_columns" ++ codec else "sushi_trellis_rows_columns" ++ codec;
            var emitted: Resolved = .{};
            try std.testing.expect(resolve(name, &inputs, &.{if (fold) .float16 else .float32}, live_args, &emitted));
        }
    };
}

test "sorted inverse shared and shared-expand reduce kernels resolve cleanly in sushi.metallib" {
    const t = std.testing;
    // 1. sushi_trellis_sorted_inverse_reduce_shared (f32 out + bf16/f32 shared, bf16 out + bf16 shared)
    for ([_]struct { out_dt: Dtype, sh_dt: Dtype }{
        .{ .out_dt = .float32, .sh_dt = .bfloat16 },
        .{ .out_dt = .float32, .sh_dt = .float32 },
        .{ .out_dt = .bfloat16, .sh_dt = .bfloat16 },
    }) |cs| {
        const ins = [_]RuntimeInput{
            .{ .name = "inner", .dtype = .float16 }, .{ .name = "inverse", .dtype = .uint32 },
            .{ .name = "svh", .dtype = .float16 },   .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "sc", .dtype = .float32 },    .{ .name = "shared", .dtype = cs.sh_dt },
        };
        const targs = [_]RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = cs.out_dt } },
            .{ .name = "ODIM", .value = .{ .int = 5120 } },
            .{ .name = "TOPK", .value = .{ .int = 6 } },
        };
        var res: Resolved = .{};
        try t.expect(resolve("sushi_trellis_sorted_inverse_reduce_shared", &ins, &.{cs.out_dt}, &targs, &res));
    }

    // 2. sushi_trellis_sorted_inverse_reduce_shared_expand (T=f32, XT=bf16/f32, SH=bf16/f32)
    for ([_]struct { t_dt: Dtype, x_dt: Dtype, sh_dt: Dtype }{
        .{ .t_dt = .float32, .x_dt = .bfloat16, .sh_dt = .bfloat16 },
        .{ .t_dt = .float32, .x_dt = .float32, .sh_dt = .float32 },
        .{ .t_dt = .bfloat16, .x_dt = .bfloat16, .sh_dt = .bfloat16 },
    }) |cs| {
        const ins = [_]RuntimeInput{
            .{ .name = "inner", .dtype = .float16 }, .{ .name = "inverse", .dtype = .uint32 },
            .{ .name = "svh", .dtype = .float16 },   .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "sc", .dtype = .float32 },    .{ .name = "shared", .dtype = cs.sh_dt },
            .{ .name = "x1", .dtype = cs.x_dt },     .{ .name = "post", .dtype = .float32 },
            .{ .name = "comb", .dtype = .float32 },
        };
        const targs = [_]RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = cs.t_dt } },
            .{ .name = "XT", .value = .{ .dtype = cs.x_dt } },
            .{ .name = "ODIM", .value = .{ .int = 5120 } },
            .{ .name = "TOPK", .value = .{ .int = 6 } },
        };
        var res: Resolved = .{};
        try t.expect(resolve("sushi_trellis_sorted_inverse_reduce_shared_expand", &ins, &.{cs.x_dt}, &targs, &res));
        try t.expect(resolve("sushi_trellis_sorted_inverse_reduce_shared_expand_fp32", &ins, &.{cs.x_dt}, &targs, &res));
    }
}

test "exl3 metallib contract: shared STQ embed PSOs resolve uniquely with no arch duplicates" {
    const t = std.testing;
    const stq_embed = trellis_mod.stq_embed;
    const dim_args = [_]RuntimeTarg{.{ .name = "DIM", .value = .{ .int = 3072 } }};
    var res_cols: Resolved = .{};
    var res_rows: Resolved = .{};
    var res_row_from_id: Resolved = .{};

    try t.expect(resolve(stq_embed.COLS_KERNEL_NAME, &.{
        .{ .name = "d", .dtype = .float16 },
        .{ .name = "had", .dtype = .float32 },
    }, &.{.float32}, &dim_args, &res_cols));

    try t.expect(resolve(stq_embed.ROWS_KERNEL_NAME, &.{
        .{ .name = "x", .dtype = .float32 },
        .{ .name = "had", .dtype = .float32 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "sel", .dtype = .int32 },
    }, &.{.float32}, &dim_args, &res_rows));

    try t.expect(resolve(stq_embed.ROW_FROM_ID_KERNEL_NAME, &.{
        .{ .name = "d", .dtype = .float16 },
        .{ .name = "suh", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "id_arr", .dtype = .int32 },
    }, &.{.float32}, &dim_args, &res_row_from_id));

    // Legacy arch-prefixed duplicate embed names must not resolve.
    var legacy_res: Resolved = .{};
    for ([_][]const u8{ "step5_embed_cols", "step5_embed_rows", "step5_embed_row_from_id" }) |legacy| {
        try t.expect(!resolve(legacy, &.{}, &.{.float32}, &dim_args, &legacy_res));
    }

    const Counter = struct {
        cols_fn: []const u8,
        rows_fn: []const u8,
        rfi_fn: []const u8,
        cols: usize = 0,
        rows: usize = 0,
        row_from_id: usize = 0,
        fn onName(self: *@This(), fn_name: []const u8) !void {
            if (std.mem.eql(u8, fn_name, self.cols_fn)) self.cols += 1;
            if (std.mem.eql(u8, fn_name, self.rows_fn)) self.rows += 1;
            if (std.mem.eql(u8, fn_name, self.rfi_fn)) self.row_from_id += 1;
        }
    };
    var ctr: Counter = .{
        .cols_fn = res_cols.fnName(),
        .rows_fn = res_rows.fnName(),
        .rfi_fn = res_row_from_id.fnName(),
    };
    try visitFunctions(&ctr, Counter.onName);
    try t.expectEqual(@as(usize, 1), ctr.cols);
    try t.expectEqual(@as(usize, 1), ctr.rows);
    try t.expectEqual(@as(usize, 1), ctr.row_from_id);
}

test "exl3 typed resolvers match legacy string-name resolution byte-for-byte without name parsing" {
    const t = std.testing;
    const spec1_dec = format.Decode.tabled(.spec1, .w15);

    // 1. Single-rate typed resolution (`CodecMeta.fromDecode`).
    const trunk_in = [_]RuntimeInput{.{ .name = "trellis", .dtype = .uint16 }};
    const trunk_args = [_]RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 80 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 1024 } },
    };
    var str_res: Resolved = .{};
    var typ_res: Resolved = .{};
    try t.expect(resolve("sushi_trellis_trunk_dense_nax_spec1_w15_t37f72431", &trunk_in, &.{.float16}, &trunk_args, &str_res));
    try t.expect(resolveSingleRateTyped(.{
        .base = "sushi_trellis_trunk_dense_nax",
        .codec = CodecMeta.fromDecode(spec1_dec, true),
    }, &trunk_in, &.{.float16}, &trunk_args, &typ_res));
    try t.expectEqualStrings(str_res.fnName(), typ_res.fnName());
    try t.expectEqualStrings(str_res.hashKey(), typ_res.hashKey());

    // 2. Mixed-rate standalone typed resolution (`resolveMixedRgTyped`).
    const rg_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const rg_args = [_]RuntimeTarg{
        .{ .name = "GROUP", .value = .{ .int = 2 } },
        .{ .name = "OTPT", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 1536 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSLOTS", .value = .{ .int = 8 } },
    };
    var rg_str: Resolved = .{};
    var rg_typ: Resolved = .{};
    const pair1_dec: format.Decode = .{ .codebook = .pair1, .window = .w16 };
    const masks = parseClassRateMasks("40x56", CodecMeta.fromDecode(pair1_dec, true)).?;
    try t.expect(resolve("sushi_trellis_rg_pair_prepared_pair1_w16_g2_40x56_tm", &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_str));
    try t.expect(resolveMixedRgTyped(.{
        .kind = "pair_prepared",
        .codec = CodecMeta.fromDecode(pair1_dec, true),
        .group = 2,
        .tile_major = true,
        .rate_masks = masks,
    }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_typ));
    try t.expectEqualStrings(rg_str.fnName(), rg_typ.fnName());
    try t.expectEqualStrings(rg_str.hashKey(), rg_typ.hashKey());

    // 3. Fused DSv41 EXL3 typed resolution (`resolveFusedFzTyped`).
    const fz_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_xg", .dtype = .float16 },
        .{ .name = "s_xu", .dtype = .float16 },
        .{ .name = "s_tg", .dtype = .uint16 },
        .{ .name = "s_tu", .dtype = .uint16 },
        .{ .name = "s_slots", .dtype = .uint32 },
    };
    const fz_outs = [_]Dtype{ .float32, .float32, .float16, .float16 };
    const fz_args = [_]RuntimeTarg{
        .{ .name = "GROUP", .value = .{ .int = 2 } },
        .{ .name = "OTPT", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 1536 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSLOTS", .value = .{ .int = 8 } },
        .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
        .{ .name = "S_ODIM", .value = .{ .int = 1536 } },
        .{ .name = "S_NHW", .value = .{ .int = 64 } },
        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
        .{ .name = "S_SHARED_ROWS", .value = .{ .int = 2 } },
        .{ .name = "FZ_AX", .value = .{ .int = 8 } },
        .{ .name = "FZ_AY", .value = .{ .int = 8 } },
        .{ .name = "FZ_BX", .value = .{ .int = 4 } },
        .{ .name = "FZ_BY", .value = .{ .int = 4 } },
        .{ .name = "FZ_NA", .value = .{ .int = 64 } },
        .{ .name = "FZ_NB", .value = .{ .int = 16 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
    };
    const fz_masks = parseClassRateMasks("64x64", CodecMeta.fromDecode(spec1_dec, true)).?;
    var fz_str: Resolved = .{};
    var fz_typ: Resolved = .{};
    try t.expect(resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_64x64_g2_shared_rows_tm", &fz_in, &fz_outs, &fz_args, &fz_str));
    try t.expect(resolveFusedFzTyped(.{
        .is_down = false,
        .a_codec = CodecMeta.fromDecode(spec1_dec, true),
        .b_codec = CodecMeta.fromDecode(spec1_dec, true),
        .b_rate_n = 64,
        .group = 2,
        .tile_major = true,
        .b_mode = .shared_rows,
        .rate_masks = fz_masks,
    }, &fz_in, &fz_outs, &fz_args, &fz_typ));
    try t.expectEqualStrings(fz_str.fnName(), fz_typ.fnName());
    try t.expectEqualStrings(fz_str.hashKey(), fz_typ.hashKey());

    const fz_smat_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_xg", .dtype = .float16 },
        .{ .name = "s_xu", .dtype = .float16 },
        .{ .name = "s_tg", .dtype = .uint16 },
        .{ .name = "s_tu", .dtype = .uint16 },
    };
    const fz_smat_outs = [_]Dtype{ .float32, .float32, .float32, .float32 };
    const fz_smat_args = [_]RuntimeTarg{
        .{ .name = "GROUP", .value = .{ .int = 2 } },
        .{ .name = "OTPT", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "TOPK", .value = .{ .int = 6 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 2304 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSLOTS", .value = .{ .int = 96 } },
        .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
        .{ .name = "S_ODIM", .value = .{ .int = 2304 } },
        .{ .name = "S_ROWS", .value = .{ .int = 16 } },
        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
        .{ .name = "S_KPH", .value = .{ .int = 1 } },
        .{ .name = "S_NSPLIT", .value = .{ .int = 4 } },
        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
        .{ .name = "S_NHW", .value = .{ .int = 80 } },
        .{ .name = "S_UNR", .value = .{ .int = 2 } },
        .{ .name = "FZ_AX", .value = .{ .int = 144 } },
        .{ .name = "FZ_AY", .value = .{ .int = 48 } },
        .{ .name = "FZ_BX", .value = .{ .int = 18 } },
        .{ .name = "FZ_BY", .value = .{ .int = 8 } },
        .{ .name = "FZ_NA", .value = .{ .int = 6912 } },
        .{ .name = "FZ_NB", .value = .{ .int = 144 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
    };
    var fz_smat_str: Resolved = .{};
    var fz_smat_typ: Resolved = .{};
    try t.expect(resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n80_t37f72431_64x64_g2_smat_tm", &fz_smat_in, &fz_smat_outs, &fz_smat_args, &fz_smat_str));
    try t.expect(resolveFusedFzTyped(.{
        .is_down = false,
        .a_codec = CodecMeta.fromDecode(spec1_dec, true),
        .b_codec = CodecMeta.fromDecode(spec1_dec, true),
        .b_rate_n = 80,
        .group = 2,
        .tile_major = true,
        .b_mode = .smat,
        .rate_masks = fz_masks,
    }, &fz_smat_in, &fz_smat_outs, &fz_smat_args, &fz_smat_typ));
    try t.expectEqualStrings(fz_smat_str.fnName(), fz_smat_typ.fnName());
    try t.expectEqualStrings(fz_smat_str.hashKey(), fz_smat_typ.hashKey());

    // 4. Qwen4 folded EXL3 typed resolution (`resolveFoldTyped`).
    const fold_in = [_]RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "suhg", .dtype = .float16 },
        .{ .name = "suhu", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "s_x", .dtype = .bfloat16 },
        .{ .name = "s_trellis", .dtype = .uint16 },
        .{ .name = "s_suh", .dtype = .float16 },
        .{ .name = "s_svh", .dtype = .float16 },
    };
    const fold_outs = [_]Dtype{ .float32, .float32, .float32 };
    const fold_args = [_]RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 44 } },
        .{ .name = "IDIM", .value = .{ .int = 2560 } },
        .{ .name = "ODIM", .value = .{ .int = 640 } },
        .{ .name = "TOPK", .value = .{ .int = 10 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "FZ_AX", .value = .{ .int = 20 } },
        .{ .name = "FZ_AY", .value = .{ .int = 40 } },
        .{ .name = "FZ_BX", .value = .{ .int = 10 } },
        .{ .name = "FZ_BY", .value = .{ .int = 20 } },
        .{ .name = "FZ_NA", .value = .{ .int = 800 } },
        .{ .name = "FZ_NB", .value = .{ .int = 200 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        .{ .name = "S_IDIM", .value = .{ .int = 2560 } },
        .{ .name = "S_ODIM", .value = .{ .int = 1280 } },
        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
        .{ .name = "S_KPH", .value = .{ .int = 1 } },
        .{ .name = "S_NSPLIT", .value = .{ .int = 20 } },
        .{ .name = "S_CHUNK", .value = .{ .int = 128 } },
        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
        .{ .name = "S_NHW", .value = .{ .int = 80 } },
        .{ .name = "S_SB1", .value = .{ .int = 640 } },
        .{ .name = "S_SB2", .value = .{ .int = 1280 } },
        .{ .name = "S_SB3", .value = .{ .int = 1280 } },
        .{ .name = "S_UNR", .value = .{ .int = 1 } },
        .{ .name = "S_R32", .value = .{ .int = 0 } },
        .{ .name = "S_SW", .value = .{ .int = 0 } },
    };
    const mcg_dec: format.Decode = .{ .codebook = .mcg, .window = .w15 };
    var fold_str: Resolved = .{};
    var fold_typ: Resolved = .{};
    try t.expect(resolve("sushi_gated_fold_pair_mcg_w15_tr_simd_spec1_w15_n80_80_t37f72431", &fold_in, &fold_outs, &fold_args, &fold_str));
    try t.expect(resolveFoldTyped(.{
        .mixed = false,
        .kind = .pair,
        .a_codec = CodecMeta.fromDecode(mcg_dec, true),
        .has_tr = true,
        .tr_simd = true,
        .b_codec = CodecMeta.fromDecode(spec1_dec, true),
        .b_rate_n = 80,
    }, &fold_in, &fold_outs, &fold_args, &fold_typ));
    try t.expectEqualStrings(fold_str.fnName(), fold_typ.fnName());
    try t.expectEqualStrings(fold_str.hashKey(), fold_typ.hashKey());

    // 5. Typed query edge guards: OOB decode table index, zero rate_masks.g, invalid clamp_limit/tile_major.
    const oob_meta = CodecMeta.fromDecode(.{ .codebook = .spec1, .window = .w15, .table = 255 }, true);
    try t.expect(oob_meta.digest == null);
    try t.expect(!resolveSingleRateTyped(.{ .base = "sushi_trellis_trunk_dense_nax", .codec = oob_meta }, &trunk_in, &.{.float16}, &trunk_args, &typ_res));
    try t.expect(!resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = CodecMeta.fromDecode(pair1_dec, true), .group = 2, .clamp_limit = 6, .rate_masks = masks }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_typ));
    try t.expect(!resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = CodecMeta.fromDecode(pair1_dec, true), .group = 2, .rate_masks = .{ .g = 0, .u = 0 } }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_typ));
    try t.expect(!resolveFusedFzTyped(.{ .is_down = false, .a_codec = CodecMeta.fromDecode(spec1_dec, true), .b_codec = CodecMeta.fromDecode(spec1_dec, true), .b_rate_n = 64, .group = 2, .rate_masks = .{ .g = 0, .u = 0 } }, &fz_in, &fz_outs, &fz_args, &fz_typ));
    try t.expect(!resolveFoldTyped(.{ .mixed = false, .kind = .pair, .a_codec = CodecMeta.fromDecode(mcg_dec, true), .tile_major = true, .has_tr = true, .tr_simd = true, .b_codec = CodecMeta.fromDecode(spec1_dec, true), .b_rate_n = 80 }, &fold_in, &fold_outs, &fold_args, &fold_typ));

    // 6. Typed rate_masks validation: reject out-of-range bits (>= served_scalar_rates.len), rates unsupported by codec, and zero up-mask on pair kinds.
    const oob_bit: u32 = @as(u32, 1) << 31;
    const rate16_bit = rateBit(&common.served_scalar_rates, 16).?; // scalar-only rate unsupported by PAIR1
    try t.expect(!resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = CodecMeta.fromDecode(pair1_dec, true), .group = 2, .rate_masks = .{ .g = masks.g | oob_bit, .u = masks.u } }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_typ));
    try t.expect(!resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = CodecMeta.fromDecode(pair1_dec, true), .group = 2, .rate_masks = .{ .g = rate16_bit, .u = masks.u } }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_typ));
    try t.expect(!resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = CodecMeta.fromDecode(pair1_dec, true), .group = 2, .rate_masks = .{ .g = masks.g, .u = 0 } }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_typ));
    try t.expect(!resolveFusedFzTyped(.{ .is_down = false, .a_codec = CodecMeta.fromDecode(spec1_dec, true), .b_codec = CodecMeta.fromDecode(spec1_dec, true), .b_rate_n = 64, .group = 2, .b_mode = .shared_rows, .rate_masks = .{ .g = fz_masks.g | oob_bit, .u = fz_masks.u } }, &fz_in, &fz_outs, &fz_args, &fz_typ));
    try t.expect(!resolveFusedFzTyped(.{ .is_down = false, .a_codec = CodecMeta.fromDecode(spec1_dec, true), .b_codec = CodecMeta.fromDecode(spec1_dec, true), .b_rate_n = 64, .group = 2, .b_mode = .shared_rows, .rate_masks = .{ .g = fz_masks.g, .u = 0 } }, &fz_in, &fz_outs, &fz_args, &fz_typ));
    try t.expect(!resolveFoldTyped(.{ .mixed = true, .kind = .pair, .a_codec = CodecMeta.fromDecode(pair1_dec, true), .rate_masks = .{ .g = rate16_bit, .u = masks.u } }, &fold_in, &fold_outs, &fold_args, &fold_typ));
    try t.expect(!resolveFoldTyped(.{ .mixed = true, .kind = .pair, .a_codec = CodecMeta.fromDecode(pair1_dec, true), .rate_masks = .{ .g = masks.g, .u = 0 } }, &fold_in, &fold_outs, &fold_args, &fold_typ));
    // Down kinds permit zero up-mask (`u = 0`) when `g` is valid, while rejecting invalid bits in either mask.
    try t.expect(validClassRateMasks(.{ .g = masks.g, .u = 0 }, CodecMeta.fromDecode(pair1_dec, true), true));
    try t.expect(!validClassRateMasks(.{ .g = masks.g, .u = oob_bit }, CodecMeta.fromDecode(pair1_dec, true), true));

    // 7. sortAndFinalize rejects cross-type bool/int FC index collisions.
    var collide: Resolved = .{};
    const cname = "sushi_test_collide";
    @memcpy(collide.fn_buf[0..cname.len], cname);
    collide.fn_len = cname.len;
    try t.expect(appendFcBool(&collide, 12, true));
    try t.expect(appendFcInt(&collide, 12, 1));
    try t.expect(!sortAndFinalize(&collide));
}

test "pair1 window 16+18 specializes single codecs and keeps mixed selection in constant N cases" {
    const t = std.testing;
    const meta = CodecMeta.fromDecode(.{ .codebook = .pair1, .window = .w16_18 }, true);
    try t.expectEqual(meta.win, parseWindowBits("1618").?);
    for ([_]u32{ 24, 44, 46, 48, 64 }) |n| {
        var single: Resolved = .{};
        try t.expect(appendPrimarySingleCodec(&single, meta, n, .{ .mult = 0, .mask = 0 }));
        try t.expect(appendSecondaryCodec(&single, meta, n));
        var count: usize = 0;
        for (single.ints[0..single.n_ints]) |fc| {
            if (fc.index != common.fc_win_mask and fc.index != common.fc_b_win_mask) continue;
            try t.expectEqual(@as(i32, if (n < 48) 0xffff else 0x3ffff), fc.value);
            count += 1;
        }
        try t.expectEqual(2, count);
    }
    var mixed: Resolved = .{};
    try t.expect(appendMixedPartA(&mixed, meta, 0, false, .{ .g = 1, .u = 1 }, false, null));
    for (mixed.ints[0..mixed.n_ints]) |fc| {
        if (fc.index == common.fc_win_mask) {
            try t.expectEqual(0x40000, fc.value);
            break;
        }
    } else return error.MissingWindowMask;
    const header = try common.buildCodecHeader(t.allocator, .{ .mixed_rate = true });
    defer t.allocator.free(header);
    try t.expect(std.mem.indexOf(u8, header, "cw.y & TRELLIS_WIN_MASK_N(N)") != null);
    try t.expect(std.mem.indexOf(u8, header, "shf + TRELLIS_WIDTH_N(N)") != null);

    // Reject W18 below K2.75 (n < 44) and reject W18/W16_18 on non-PAIR1 codebooks.
    const w18_meta = CodecMeta.fromDecode(.{ .codebook = .pair1, .window = .w18 }, true);
    const rate42_bit = rateBit(&common.served_scalar_rates, 42).?;
    const rate44_bit = rateBit(&common.served_scalar_rates, 44).?;
    var bad: Resolved = .{};
    try t.expect(!appendPrimarySingleCodec(&bad, w18_meta, 42, .{ .mult = 0, .mask = 0 }));
    try t.expect(!appendSecondaryCodec(&bad, w18_meta, 42));
    try t.expect(!validClassRateMasks(.{ .g = rate42_bit, .u = rate44_bit }, w18_meta, false));
    try t.expect(validClassRateMasks(.{ .g = rate44_bit, .u = rate44_bit }, w18_meta, false));
    for ([_]format.Window{ .w18, .w16_18 }) |bad_win| {
        const bad_spec1 = CodecMeta.fromDecode(.{ .codebook = .spec1, .window = bad_win, .table = tables.index(tables.lookup("spec1-w16").?) }, true);
        try t.expect(!appendPrimarySingleCodec(&bad, bad_spec1, 64, .{ .mult = 0, .mask = 0 }));
        try t.expect(!appendSecondaryCodec(&bad, bad_spec1, 64));
        try t.expect(!appendMixedPartA(&bad, bad_spec1, 2, false, .{ .g = rate44_bit, .u = rate44_bit }, false, null));
        try t.expect(!validClassRateMasks(.{ .g = rate44_bit, .u = rate44_bit }, bad_spec1, false));
    }
}

test "group-2 SIMD pair GEMV switches between unrolled and _lr specs by GPU generation" {
    const t = std.testing;
    const os: device.Os = .{ .major = 26, .minor = 4 };
    const g13 = device.Profile.from("applegpu_g13s", os, false);
    const g16 = device.Profile.from("applegpu_g16s", os, false);
    const g17 = device.Profile.from("applegpu_g17s", os, false);
    const g18 = device.Profile.from("applegpu_g18s", os, false);
    try t.expect(!trellis_mod.policy.lowRegPairG2(device.Profile.from("", os, false)));
    try t.expect(!trellis_mod.policy.lowRegPairG2(g13));
    try t.expect(!trellis_mod.policy.lowRegPairG2(g16));
    try t.expect(trellis_mod.policy.lowRegPairG2(g17));
    try t.expect(trellis_mod.policy.lowRegPairG2(g18));

    const pair1_dec: format.Decode = .{ .codebook = .pair1, .window = .w16 };
    const pair1_meta = CodecMeta.fromDecode(pair1_dec, true);
    const spec1_dec: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = tables.index(tables.lookup("spec1-w15").?) };
    const spec1_meta = CodecMeta.fromDecode(spec1_dec, true);

    // 1. Single-rate pair_gemv_prepared_grouped_g2
    const sr_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
    };
    const sr_args = [_]RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 64 } },
        .{ .name = "IDIM", .value = .{ .int = 256 } },
        .{ .name = "ODIM", .value = .{ .int = 256 } },
        .{ .name = "TOPK", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "GROUP", .value = .{ .int = 2 } },
    };

    // 2. Mixed-rate standalone rg_pair_prepared_g2
    const rg_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const rg_args = [_]RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 2304 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "GROUP", .value = .{ .int = 2 } },
    };
    const rg_masks = ClassRateMasks{
        .g = rateBit(&common.served_scalar_rates, 40).?,
        .u = rateBit(&common.served_scalar_rates, 56).?,
    };

    // 3. Fused DSv41 fz_pair_g2 (SIMD shared_rows)
    const fz_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_xg", .dtype = .float16 },
        .{ .name = "s_xu", .dtype = .float16 },
        .{ .name = "s_tg", .dtype = .uint16 },
        .{ .name = "s_tu", .dtype = .uint16 },
        .{ .name = "s_slots", .dtype = .uint32 },
    };
    const fz_outs = [_]Dtype{ .float32, .float32, .float16, .float16 };
    const fz_args = [_]RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 2304 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "GROUP", .value = .{ .int = 2 } },
        .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
        .{ .name = "S_ODIM", .value = .{ .int = 2304 } },
        .{ .name = "S_NHW", .value = .{ .int = 64 } },
        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
        .{ .name = "S_SHARED_ROWS", .value = .{ .int = 4 } },
        .{ .name = "FZ_AX", .value = .{ .int = 72 } },
        .{ .name = "FZ_AY", .value = .{ .int = 32 } },
        .{ .name = "FZ_BX", .value = .{ .int = 144 } },
        .{ .name = "FZ_BY", .value = .{ .int = 1 } },
        .{ .name = "FZ_NA", .value = .{ .int = 9216 } },
        .{ .name = "FZ_NB", .value = .{ .int = 288 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
    };
    const fz_masks = ClassRateMasks{
        .g = rateBit(&common.served_scalar_rates, 64).?,
        .u = rateBit(&common.served_scalar_rates, 64).?,
    };

    var sr_g13: Resolved = .{};
    var rg_g13: Resolved = .{};
    var fz_g13: Resolved = .{};
    for ([_]device.Profile{ g13, g16 }) |prof| {
        const sc = device.withProfile(prof);
        defer sc.end();

        var sr_s: Resolved = .{};
        var sr_t: Resolved = .{};
        try t.expect(resolve("sushi_trellis_pair_gemv_prepared_grouped_g2_pair1", &sr_in, &.{ .float32, .float32 }, &sr_args, &sr_s));
        try t.expect(resolveSingleRateTyped(.{ .base = "sushi_trellis_pair_gemv_prepared_grouped_g2", .codec = pair1_meta }, &sr_in, &.{ .float32, .float32 }, &sr_args, &sr_t));
        try t.expectEqualStrings(sr_s.fnName(), sr_t.fnName());
        try t.expectEqualStrings(sr_s.hashKey(), sr_t.hashKey());
        try t.expect(std.mem.indexOf(u8, sr_s.fnName(), "_g2_lr") == null);
        try t.expect(std.mem.indexOf(u8, sr_s.fnName(), "_g2_") != null);

        var rg_s: Resolved = .{};
        var rg_t: Resolved = .{};
        try t.expect(resolve("sushi_trellis_rg_pair_prepared_pair1_w16_g2_40x56_tm", &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_s));
        try t.expect(resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = pair1_meta, .group = 2, .tile_major = true, .rate_masks = rg_masks }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_t));
        try t.expectEqualStrings(rg_s.fnName(), rg_t.fnName());
        try t.expectEqualStrings(rg_s.hashKey(), rg_t.hashKey());
        try t.expect(std.mem.indexOf(u8, rg_s.fnName(), "_g2_lr") == null);
        try t.expect(!resolve("sushi_trellis_rg_pair_prepared_pair1_w16_g2_40x56_lr_tm", &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_t));

        var fz_s: Resolved = .{};
        var fz_t: Resolved = .{};
        try t.expect(resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_64x64_g2_shared_rows_tm", &fz_in, &fz_outs, &fz_args, &fz_s));
        try t.expect(resolveFusedFzTyped(.{ .is_down = false, .a_codec = spec1_meta, .b_codec = spec1_meta, .b_rate_n = 64, .group = 2, .tile_major = true, .b_mode = .shared_rows, .rate_masks = fz_masks }, &fz_in, &fz_outs, &fz_args, &fz_t));
        try t.expectEqualStrings(fz_s.fnName(), fz_t.fnName());
        try t.expectEqualStrings(fz_s.hashKey(), fz_t.hashKey());
        try t.expect(std.mem.indexOf(u8, fz_s.fnName(), "_g2_lr") == null);
        try t.expect(!resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_64x64_g2_shared_rows_lr_tm", &fz_in, &fz_outs, &fz_args, &fz_t));

        if (prof.generation == 13) {
            sr_g13 = sr_s;
            rg_g13 = rg_s;
            fz_g13 = fz_s;
        }
    }

    {
        const sc = device.withProfile(g17);
        defer sc.end();

        // Single-rate: logical _g2 and explicit _g2_lr both resolve to _g2_lr on gen >= 17.
        var sr_s: Resolved = .{};
        var sr_lr: Resolved = .{};
        var sr_t: Resolved = .{};
        try t.expect(resolve("sushi_trellis_pair_gemv_prepared_grouped_g2_pair1", &sr_in, &.{ .float32, .float32 }, &sr_args, &sr_s));
        try t.expect(resolve("sushi_trellis_pair_gemv_prepared_grouped_g2_lr_pair1", &sr_in, &.{ .float32, .float32 }, &sr_args, &sr_lr));
        try t.expect(resolveSingleRateTyped(.{ .base = "sushi_trellis_pair_gemv_prepared_grouped_g2", .codec = pair1_meta }, &sr_in, &.{ .float32, .float32 }, &sr_args, &sr_t));
        try t.expectEqualStrings(sr_s.fnName(), sr_lr.fnName());
        try t.expectEqualStrings(sr_s.fnName(), sr_t.fnName());
        try t.expectEqualStrings(sr_s.hashKey(), sr_t.hashKey());
        try t.expect(std.mem.indexOf(u8, sr_s.fnName(), "_g2_lr_") != null);
        try t.expect(!std.mem.eql(u8, sr_g13.fnName(), sr_s.fnName()));
        try t.expect(!std.mem.eql(u8, sr_g13.hashKey(), sr_s.hashKey()));

        // Mixed-rate standalone: both unsuffixed and _lr runtime names resolve to _g2_lr on gen >= 17.
        var rg_s: Resolved = .{};
        var rg_lr: Resolved = .{};
        var rg_t: Resolved = .{};
        try t.expect(resolve("sushi_trellis_rg_pair_prepared_pair1_w16_g2_40x56_tm", &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_s));
        try t.expect(resolve("sushi_trellis_rg_pair_prepared_pair1_w16_g2_40x56_lr_tm", &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_lr));
        try t.expect(resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = pair1_meta, .group = 2, .tile_major = true, .rate_masks = rg_masks }, &rg_in, &.{ .float32, .float32 }, &rg_args, &rg_t));
        try t.expectEqualStrings(rg_s.fnName(), rg_lr.fnName());
        try t.expectEqualStrings(rg_s.fnName(), rg_t.fnName());
        try t.expectEqualStrings(rg_s.hashKey(), rg_t.hashKey());
        try t.expect(std.mem.indexOf(u8, rg_s.fnName(), "_g2_lr_") != null);
        try t.expect(!std.mem.eql(u8, rg_g13.fnName(), rg_s.fnName()));
        try t.expect(!std.mem.eql(u8, rg_g13.hashKey(), rg_s.hashKey()));

        // Fused DSv41 SIMD: both unsuffixed and _lr runtime names resolve to _g2_lr on gen >= 17.
        var fz_s: Resolved = .{};
        var fz_lr: Resolved = .{};
        var fz_t: Resolved = .{};
        try t.expect(resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_64x64_g2_shared_rows_tm", &fz_in, &fz_outs, &fz_args, &fz_s));
        try t.expect(resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n64_t37f72431_64x64_g2_shared_rows_lr_tm", &fz_in, &fz_outs, &fz_args, &fz_lr));
        try t.expect(resolveFusedFzTyped(.{ .is_down = false, .a_codec = spec1_meta, .b_codec = spec1_meta, .b_rate_n = 64, .group = 2, .tile_major = true, .b_mode = .shared_rows, .rate_masks = fz_masks }, &fz_in, &fz_outs, &fz_args, &fz_t));
        try t.expectEqualStrings(fz_s.fnName(), fz_lr.fnName());
        try t.expectEqualStrings(fz_s.fnName(), fz_t.fnName());
        try t.expectEqualStrings(fz_s.hashKey(), fz_t.hashKey());
        try t.expect(std.mem.indexOf(u8, fz_s.fnName(), "_g2_lr_") != null);
        try t.expect(!std.mem.eql(u8, fz_g13.fnName(), fz_s.fnName()));
        try t.expect(!std.mem.eql(u8, fz_g13.hashKey(), fz_s.hashKey()));

        // Negative guards on gen >= 17: g0, g4, down_prepared, _snax, _smat, and non-prepared pair never get _lr.
        var neg: Resolved = .{};
        const rg_g0_args = rg_args[0 .. rg_args.len - 1];
        try t.expect(resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = pair1_meta, .group = 0, .tile_major = true, .rate_masks = rg_masks }, &rg_in, &.{ .float32, .float32 }, rg_g0_args, &neg));
        try t.expect(std.mem.indexOf(u8, neg.fnName(), "_lr") == null);

        var rg_g4_args = rg_args;
        rg_g4_args[0] = .{ .name = "OTPT", .value = .{ .int = 1 } };
        rg_g4_args[6] = .{ .name = "GROUP", .value = .{ .int = 4 } };
        try t.expect(resolveMixedRgTyped(.{ .kind = "pair_prepared", .codec = pair1_meta, .group = 4, .tile_major = true, .rate_masks = rg_masks }, &rg_in, &.{ .float32, .float32 }, &rg_g4_args, &neg));
        try t.expect(std.mem.indexOf(u8, neg.fnName(), "_lr") == null);
        try t.expect(!resolve("sushi_trellis_rg_pair_prepared_pair1_w16_g4_40x56_lr_tm", &rg_in, &.{ .float32, .float32 }, &rg_g4_args, &neg));

        const rg_down_in = [_]RuntimeInput{
            .{ .name = "middle", .dtype = .float16 },
            .{ .name = "trellis", .dtype = .uint16 },
            .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "meta", .dtype = .uint32 },
        };
        const rg_down_args = [_]RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 2304 } },
            .{ .name = "ODIM", .value = .{ .int = 5120 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "GROUP", .value = .{ .int = 2 } },
        };
        const down_masks = ClassRateMasks{ .g = rateBit(&common.served_scalar_rates, 40).?, .u = 0 };
        try t.expect(resolveMixedRgTyped(.{ .kind = "down_prepared", .codec = pair1_meta, .group = 2, .tile_major = true, .rate_masks = down_masks }, &rg_down_in, &.{.float16}, &rg_down_args, &neg));
        try t.expect(std.mem.indexOf(u8, neg.fnName(), "_lr") == null);
        try t.expect(!resolve("sushi_trellis_rg_down_prepared_pair1_w16_g2_40x0_lr_tm", &rg_down_in, &.{.float16}, &rg_down_args, &neg));

        const fz_smat_in = [_]RuntimeInput{
            .{ .name = "prep", .dtype = .float16 },
            .{ .name = "tg", .dtype = .uint16 },
            .{ .name = "tu", .dtype = .uint16 },
            .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "meta", .dtype = .uint32 },
            .{ .name = "s_xg", .dtype = .float16 },
            .{ .name = "s_xu", .dtype = .float16 },
            .{ .name = "s_tg", .dtype = .uint16 },
            .{ .name = "s_tu", .dtype = .uint16 },
        };
        const fz_smat_outs = [_]Dtype{ .float32, .float32, .float32, .float32 };
        const fz_smat_args = [_]RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "TOPK", .value = .{ .int = 8 } },
            .{ .name = "IDIM", .value = .{ .int = 5120 } },
            .{ .name = "ODIM", .value = .{ .int = 2304 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "GROUP", .value = .{ .int = 2 } },
            .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
            .{ .name = "S_ODIM", .value = .{ .int = 2304 } },
            .{ .name = "S_ROWS", .value = .{ .int = 16 } },
            .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
            .{ .name = "S_TGRP", .value = .{ .int = 4 } },
            .{ .name = "S_KPH", .value = .{ .int = 1 } },
            .{ .name = "S_NSPLIT", .value = .{ .int = 4 } },
            .{ .name = "S_FOLD", .value = .{ .int = 0 } },
            .{ .name = "S_NHW", .value = .{ .int = 80 } },
            .{ .name = "S_UNR", .value = .{ .int = 2 } },
            .{ .name = "FZ_AX", .value = .{ .int = 144 } },
            .{ .name = "FZ_AY", .value = .{ .int = 48 } },
            .{ .name = "FZ_BX", .value = .{ .int = 18 } },
            .{ .name = "FZ_BY", .value = .{ .int = 8 } },
            .{ .name = "FZ_NA", .value = .{ .int = 6912 } },
            .{ .name = "FZ_NB", .value = .{ .int = 144 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
        };
        try t.expect(resolveFusedFzTyped(.{ .is_down = false, .a_codec = spec1_meta, .b_codec = spec1_meta, .b_rate_n = 80, .group = 2, .tile_major = true, .b_mode = .smat, .rate_masks = fz_masks }, &fz_smat_in, &fz_smat_outs, &fz_smat_args, &neg));
        try t.expect(std.mem.indexOf(u8, neg.fnName(), "_lr") == null);
        try t.expect(!resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n80_t37f72431_64x64_g2_smat_lr_tm", &fz_smat_in, &fz_smat_outs, &fz_smat_args, &neg));

        const fz_snax_args = [_]RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "TOPK", .value = .{ .int = 8 } },
            .{ .name = "IDIM", .value = .{ .int = 5120 } },
            .{ .name = "ODIM", .value = .{ .int = 2304 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "GROUP", .value = .{ .int = 2 } },
            .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
            .{ .name = "S_ODIM", .value = .{ .int = 2304 } },
            .{ .name = "S_ROWS", .value = .{ .int = 4 } },
            .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
            .{ .name = "S_TGRP", .value = .{ .int = 4 } },
            .{ .name = "S_KPH", .value = .{ .int = 1 } },
            .{ .name = "S_NSPLIT", .value = .{ .int = 4 } },
            .{ .name = "S_CHUNK", .value = .{ .int = 512 } },
            .{ .name = "S_FOLD", .value = .{ .int = 0 } },
            .{ .name = "S_NHW", .value = .{ .int = 80 } },
            .{ .name = "S_SB1", .value = .{ .int = 2304 } },
            .{ .name = "S_SB2", .value = .{ .int = 2304 } },
            .{ .name = "S_SB3", .value = .{ .int = 2304 } },
            .{ .name = "S_UNR", .value = .{ .int = 2 } },
            .{ .name = "S_R32", .value = .{ .int = 1 } },
            .{ .name = "S_SW", .value = .{ .int = 1 } },
            .{ .name = "FZ_AX", .value = .{ .int = 144 } },
            .{ .name = "FZ_AY", .value = .{ .int = 48 } },
            .{ .name = "FZ_BX", .value = .{ .int = 18 } },
            .{ .name = "FZ_BY", .value = .{ .int = 8 } },
            .{ .name = "FZ_NA", .value = .{ .int = 6912 } },
            .{ .name = "FZ_NB", .value = .{ .int = 144 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
        };
        try t.expect(resolveFusedFzTyped(.{ .is_down = false, .a_codec = spec1_meta, .b_codec = spec1_meta, .b_rate_n = 80, .group = 2, .tile_major = true, .b_mode = .snax, .rate_masks = fz_masks }, &fz_smat_in, &fz_smat_outs, &fz_snax_args, &neg));
        try t.expect(std.mem.indexOf(u8, neg.fnName(), "_lr") == null);
        try t.expect(!resolve("sushi_trellis_fz_pair_spec1_w15_t37f72431_sspec1_w15_n80_t37f72431_64x64_g2_snax_lr_tm", &fz_smat_in, &fz_smat_outs, &fz_snax_args, &neg));

        const sr_down_in = [_]RuntimeInput{
            .{ .name = "middle", .dtype = .float16 },
            .{ .name = "trellis", .dtype = .uint16 },
            .{ .name = "slots", .dtype = .uint32 },
        };
        const sr_down_args = [_]RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = 64 } },
            .{ .name = "IDIM", .value = .{ .int = 256 } },
            .{ .name = "ODIM", .value = .{ .int = 256 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "GROUP", .value = .{ .int = 2 } },
        };
        try t.expect(resolveSingleRateTyped(.{ .base = "sushi_trellis_down_prepared_grouped_g2", .codec = pair1_meta }, &sr_down_in, &.{.float16}, &sr_down_args, &neg));
        try t.expect(std.mem.indexOf(u8, neg.fnName(), "_lr") == null);
    }
}

test "metallib_trellis: NSG and NSPLIT=1 resolution on DS4.1 fz_*_snax and rg_*_prepared (g0/g2)" {
    const t = std.testing;
    const pair_in = [_]RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_xg", .dtype = .float16 },
        .{ .name = "s_xu", .dtype = .float16 },
        .{ .name = "s_tg", .dtype = .uint16 },
        .{ .name = "s_tu", .dtype = .uint16 },
    };
    const pair_outs = [_]Dtype{ .float32, .float32, .float32, .float32 };
    const down_in = [_]RuntimeInput{
        .{ .name = "middle", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_x", .dtype = .float16 },
        .{ .name = "s_trellis", .dtype = .uint16 },
        .{ .name = "s_svh", .dtype = .float16 },
    };
    const down_outs = [_]Dtype{ .float16, .float32 };

    // g0 fz_pair_snax with IDIM=5120, NSPLIT=1, NSG=16 (unblocked by capPairDevicePreparedNsg)
    const p_g0_args = [_]RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "TOPK", .value = .{ .int = 6 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 2304 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSG", .value = .{ .int = 16 } },
        .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
        .{ .name = "S_ODIM", .value = .{ .int = 2304 } },
        .{ .name = "S_ROWS", .value = .{ .int = 1 } },
        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
        .{ .name = "S_KPH", .value = .{ .int = 1 } },
        .{ .name = "S_NSPLIT", .value = .{ .int = 4 } },
        .{ .name = "S_CHUNK", .value = .{ .int = 512 } },
        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
        .{ .name = "S_NHW", .value = .{ .int = 96 } },
        .{ .name = "S_SB1", .value = .{ .int = 2304 } },
        .{ .name = "S_SB2", .value = .{ .int = 2304 } },
        .{ .name = "S_SB3", .value = .{ .int = 2304 } },
        .{ .name = "S_UNR", .value = .{ .int = 2 } },
        .{ .name = "S_R32", .value = .{ .int = 1 } },
        .{ .name = "S_SW", .value = .{ .int = 1 } },
        .{ .name = "FZ_AX", .value = .{ .int = 72 } },
        .{ .name = "FZ_AY", .value = .{ .int = 6 } },
        .{ .name = "FZ_BX", .value = .{ .int = 18 } },
        .{ .name = "FZ_BY", .value = .{ .int = 1 } },
        .{ .name = "FZ_NA", .value = .{ .int = 864 } },
        .{ .name = "FZ_NB", .value = .{ .int = 144 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
    };
    var res: Resolved = .{};
    try t.expect(resolve("sushi_trellis_fz_pair_pair1_w16_sspec1_w15_n96_t37f72431_40x40_g0_snax_tm", &pair_in, &pair_outs, &p_g0_args, &res));

    // Reject indivisible pair NSG=6 on 5120/1 (320 % 12 != 0)
    var p_g0_bad = p_g0_args;
    p_g0_bad[6] = .{ .name = "NSG", .value = .{ .int = 6 } };
    try t.expect(!resolve("sushi_trellis_fz_pair_pair1_w16_sspec1_w15_n96_t37f72431_40x40_g0_snax_tm", &pair_in, &pair_outs, &p_g0_bad, &res));

    // g2 and g4 fz_pair_g*_snax with IDIM=5120, NSPLIT=1, NSG=16
    const p_g2_args = [_]RuntimeTarg{.{ .name = "GROUP", .value = .{ .int = 2 } }} ++ p_g0_args;
    try t.expect(resolve("sushi_trellis_fz_pair_pair1_w16_sspec1_w15_n96_t37f72431_40x40_g2_snax_tm", &pair_in, &pair_outs, &p_g2_args, &res));
    const p_g4_args = [_]RuntimeTarg{.{ .name = "GROUP", .value = .{ .int = 4 } }} ++ p_g0_args;
    try t.expect(resolve("sushi_trellis_fz_pair_pair1_w16_sspec1_w15_n96_t37f72431_40x40_g4_snax_tm", &pair_in, &pair_outs, &p_g4_args, &res));

    // g0/g2 fz_down_snax with IDIM=2304, NSG=6 passes; NSG=16 (144 % 32 != 0) rejected
    const d_g0_args = [_]RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "IDIM", .value = .{ .int = 2304 } },
        .{ .name = "ODIM", .value = .{ .int = 5120 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSG", .value = .{ .int = 6 } },
        .{ .name = "S_IDIM", .value = .{ .int = 2304 } },
        .{ .name = "S_ODIM", .value = .{ .int = 5120 } },
        .{ .name = "S_ROWS", .value = .{ .int = 1 } },
        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
        .{ .name = "S_KPH", .value = .{ .int = 1 } },
        .{ .name = "S_NSPLIT", .value = .{ .int = 4 } },
        .{ .name = "S_CHUNK", .value = .{ .int = 512 } },
        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
        .{ .name = "S_NHW", .value = .{ .int = 96 } },
        .{ .name = "S_SB1", .value = .{ .int = 5120 } },
        .{ .name = "S_SB2", .value = .{ .int = 5120 } },
        .{ .name = "S_SB3", .value = .{ .int = 5120 } },
        .{ .name = "S_UNR", .value = .{ .int = 2 } },
        .{ .name = "S_R32", .value = .{ .int = 1 } },
        .{ .name = "S_SW", .value = .{ .int = 1 } },
        .{ .name = "FZ_AX", .value = .{ .int = 160 } },
        .{ .name = "FZ_AY", .value = .{ .int = 6 } },
        .{ .name = "FZ_BX", .value = .{ .int = 40 } },
        .{ .name = "FZ_BY", .value = .{ .int = 1 } },
        .{ .name = "FZ_NA", .value = .{ .int = 960 } },
        .{ .name = "FZ_NB", .value = .{ .int = 160 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
    };
    try t.expect(resolve("sushi_trellis_fz_down_pair1_w16_sspec1_w15_n96_t37f72431_40x0_g0_snax_tm", &down_in, &down_outs, &d_g0_args, &res));
    const d_g2_args = [_]RuntimeTarg{.{ .name = "GROUP", .value = .{ .int = 2 } }} ++ d_g0_args;
    try t.expect(resolve("sushi_trellis_fz_down_pair1_w16_sspec1_w15_n96_t37f72431_40x0_g2_snax_tm", &down_in, &down_outs, &d_g2_args, &res));
    const d_g4_args = [_]RuntimeTarg{.{ .name = "GROUP", .value = .{ .int = 4 } }} ++ d_g0_args;
    try t.expect(resolve("sushi_trellis_fz_down_pair1_w16_sspec1_w15_n96_t37f72431_40x0_g4_snax_tm", &down_in, &down_outs, &d_g4_args, &res));
    var d_g0_bad = d_g0_args;
    d_g0_bad[5] = .{ .name = "NSG", .value = .{ .int = 16 } };
    try t.expect(!resolve("sushi_trellis_fz_down_pair1_w16_sspec1_w15_n96_t37f72431_40x0_g0_snax_tm", &down_in, &down_outs, &d_g0_bad, &res));

    // Standalone g0 rg_pair_prepared (NSPLIT=1, NSG=16) and rg_down_prepared (NSG=6) for SharedRedo parity
    const rg_p_args = [_]RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "TOPK", .value = .{ .int = 1 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 2304 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSG", .value = .{ .int = 16 } },
    };
    try t.expect(resolve("sushi_trellis_rg_pair_prepared_pair1_w16_40x40_tm", pair_in[0..5], &.{ .float32, .float32 }, &rg_p_args, &res));
    const rg_d_args = [_]RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "IDIM", .value = .{ .int = 2304 } },
        .{ .name = "ODIM", .value = .{ .int = 5120 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "NSG", .value = .{ .int = 6 } },
    };
    try t.expect(resolve("sushi_trellis_rg_down_prepared_pair1_w16_40x0_tm", down_in[0..4], &.{.float16}, &rg_d_args, &res));

    // Lossless F16 KPAR=8/4 resident GEMM resolution (pair-major + pack)
    const kpar_in = [_]RuntimeInput{
        .{ .name = "x", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "eids", .dtype = .uint32 },
        .{ .name = "wstarts", .dtype = .uint32 },
        .{ .name = "wnlive", .dtype = .uint32 },
    };
    const kpar_args = [_]RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 40 } },
        .{ .name = "IDIM", .value = .{ .int = 5120 } },
        .{ .name = "ODIM", .value = .{ .int = 2304 } },
        .{ .name = "WIN", .value = .{ .int = 65568 } },
        .{ .name = "IT_STRIDE", .value = .{ .int = 320 } },
        .{ .name = "OT_STRIDE", .value = .{ .int = 144 } },
        .{ .name = "IT_LO", .value = .{ .int = 0 } },
        .{ .name = "OT_LO", .value = .{ .int = 0 } },
    };
    try t.expect(resolve("sushi_trellis_resident_gemm_kpar_pm_pair1", &kpar_in, &.{.float16}, &kpar_args, &res));
    try t.expect(resolve("sushi_trellis_resident_gemm_kpar_pair1", &kpar_in, &.{.float16}, &kpar_args, &res));
}
