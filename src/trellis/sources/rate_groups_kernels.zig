//! Pure Metal source templates, mixed-rate codegen builders, and stage/slot layout constants for
//! EXL3 rate-grouped layers. Imports only `std` and the EXL3 Metal source leaves (`kernels_source_*`).
const std = @import("std");
const src_f16 = @import("kernels_source_f16.zig");
const src_i8 = @import("kernels_source_i8.zig");
const src_fused = @import("kernels_source_fused.zig");

/// Maximum rate groups per layer (comptime-checked against `layout.max_groups`).
pub const max_groups: usize = 32;

/// Groups read directly by `MID_PLANES_*` and `PREFILL_REDUCE_PLANES_SOURCE` (comptime-checked against `rate_groups.DIRECT_PLANES`).
pub const DIRECT_PLANES: usize = 6;

const N_DECL = "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n";

const PAIR_LOOP = "for (uint proj = 0u; proj < 2u; proj++) {\n";

/// The decode kernels: pair and fused-mid down that prepare their own inputs, pair_split (proj split across grid.z),
/// and the pair and down that read the inputs `pairPrepare` and `midMixed` made once per slot.
pub const Kind = enum {
    pair,
    down,
    pair_prepared,
    down_prepared,
    pair_split,

    pub fn isDown(self: Kind) bool {
        return self == .down or self == .down_prepared;
    }
};

/// One rate class of a layer: gate and up n of the pair kernel, or down n (`up` 0).
pub const RateClass = struct { gate: u32, up: u32 = 0 };

fn caseHead(out: *std.ArrayList(u8), alloc: std.mem.Allocator, n: u32) !void {
    try out.print(alloc, "constexpr uint N = {d}u;\nconstexpr uint PACKED_HW = N;\nconstexpr uint PACKED_W = N / 2u;\n", .{n});
}

fn replaceMatched(alloc: std.mem.Allocator, src: []const u8, comptime rules: anytype) !struct { text: []u8, hits: u32 } {
    var cur = try alloc.dupe(u8, src);
    errdefer alloc.free(cur);
    var hits: u32 = 0;
    inline for (rules, 0..) |pat, idx| {
        if (std.mem.indexOf(u8, cur, pat[0]) != null) {
            const next = try replaceEvery(alloc, cur, pat[0], pat[1]);
            alloc.free(cur);
            cur = next;
            hits |= @as(u32, 1) << idx;
        }
    }
    return .{ .text = cur, .hits = hits };
}

/// A funnel decode source reading `layout.tileMajor` tiles: the first tile of a threadgroup's K range and the strides of
/// an iteration's k-tiles, in place of the pack order's. The non-funnel arms keep the pack order and never run.
fn retile(alloc: std.mem.Allocator, src: []const u8) ![]u8 {
    const s = try replaceMatched(alloc, src, .{
        .{ "(size_t)OT * PACKED_W", "(size_t)2u * PACKED_W" },
        .{ "SGS * OT * PACKED_W", "SGS * 2u * PACKED_W" },
    });
    defer alloc.free(s.text);
    if (s.hits == 0) return error.RateGroupSourceAnchor;
    const h = "((((size_t)(ot >> 1u) * (size_t)IT + ";
    const t = ") << 1u) + (ot & 1u)) * PACKED_W";
    const r = try replaceMatched(alloc, s.text, .{
        .{ "((size_t)(tk0 + tk_off) * (size_t)OT + ot) * PACKED_W", h ++ "(tk0 + tk_off)" ++ t },
        .{ "((size_t)tk_off * (size_t)OT + ot) * PACKED_W", h ++ "tk_off" ++ t },
        .{ "((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W", h ++ "(tk0 + sg)" ++ t },
        .{ "((size_t)sg * (size_t)OT + ot) * PACKED_W", h ++ "sg" ++ t },
    });
    if (r.hits == 0) {
        alloc.free(r.text);
        return error.RateGroupSourceAnchor;
    }
    return r.text;
}

pub const ResidentRules = struct {
    down: bool = false,
    pack_pair: bool = false,
    shared_nax_pair: bool = false,
    pm_down: enum { none, grouped, ungrouped } = .none,
    mid: bool = false,
    mixed_kind: ?Kind = null,

    pub fn mixed(kind: Kind, group: c_int, pack_order: bool, pair_major: bool) ResidentRules {
        return .{
            .down = kind.isDown(),
            .pack_pair = !kind.isDown() and pack_order,
            .pm_down = if (!kind.isDown() or !pair_major) .none else if (group > 0) .grouped else .ungrouped,
            .mid = kind == .down,
            .mixed_kind = kind,
        };
    }
};

fn patchResidentBody(a: std.mem.Allocator, body: []const u8, rules: ResidentRules, comptime folded: bool) ![:0]u8 {
    const ot_s = if (folded) "(OT_STRIDE != 0 ? uint(OT_STRIDE) : OT)" else "OT_STRIDE";
    const it_s = if (folded) "(OT_STRIDE != 0 ? uint(OT_STRIDE) : IT)" else "OT_STRIDE";
    const lo = if (folded) "uint(OT_LO)" else "OT_LO";
    const res = if (rules.down) try replaceMatched(a, body, .{
        .{ "(size_t)IT + tk_off", "(size_t)" ++ it_s ++ " + " ++ lo ++ " + tk_off" },
        .{ "(size_t)IT + (tk0 + tk_off)", "(size_t)" ++ it_s ++ " + " ++ lo ++ " + (tk0 + tk_off)" },
        .{ "(size_t)IT + sg", "(size_t)" ++ it_s ++ " + " ++ lo ++ " + sg" },
        .{ "(size_t)IT + (tk0 + sg)", "(size_t)" ++ it_s ++ " + " ++ lo ++ " + (tk0 + sg)" },
        .{ "(size_t)eid * (size_t)(IDIM) + base", if (folded) "(size_t)eid * (size_t)(OT_STRIDE != 0 ? (uint(OT_STRIDE) * 16u) : uint(IDIM)) + uint(OT_LO) * 16u + base" else "(size_t)eid * (size_t)(OT_STRIDE * 16u) + OT_LO * 16u + base" },
    }) else if (folded) try replaceMatched(a, body, .{
        .{ "(size_t)OT + ot", "(size_t)" ++ ot_s ++ " + " ++ lo ++ " + ot" },
        .{ "(size_t)OT * PACKED_W", "(size_t)" ++ ot_s ++ " * PACKED_W" },
        .{ "(size_t)(FC_B13 ? 2u : OT) * PACKED_W", "(size_t)(FC_B13 ? 2u : " ++ ot_s ++ ") * PACKED_W" },
        .{ "SGS * OT * PACKED_W", "SGS * " ++ ot_s ++ " * PACKED_W" },
        .{ "(size_t)tk0 * OT + ot0", "(size_t)tk0 * " ++ ot_s ++ " + " ++ lo ++ " + ot0" },
        .{ "- tk0) * OT * PACKED_W", "- tk0) * " ++ ot_s ++ " * PACKED_W" },
    }) else try replaceMatched(a, body, .{
        .{ "(size_t)OT + ot", "(size_t)" ++ ot_s ++ " + " ++ lo ++ " + ot" },
        .{ "(size_t)OT * PACKED_W", "(size_t)" ++ ot_s ++ " * PACKED_W" },
        .{ "SGS * OT * PACKED_W", "SGS * " ++ ot_s ++ " * PACKED_W" },
        .{ "(size_t)tk0 * OT + ot0", "(size_t)tk0 * " ++ ot_s ++ " + " ++ lo ++ " + ot0" },
        .{ "- tk0) * OT * PACKED_W", "- tk0) * " ++ ot_s ++ " * PACKED_W" },
    });
    defer a.free(res.text);
    if (rules.down) {
        if (rules.mid and (res.hits & 16) == 0) return error.RateGroupSourceAnchor;
        if (rules.pm_down == .grouped and (res.hits & 5) == 0) return error.RateGroupSourceAnchor;
        if (rules.pm_down == .ungrouped and (res.hits & 10) == 0) return error.RateGroupSourceAnchor;
    } else {
        const stride_mask: u32 = if (folded) 14 else 6;
        const snax_mask: u32 = if (folded) 48 else 24;
        if (rules.pack_pair and ((res.hits & 1) == 0 or (res.hits & stride_mask) == 0)) return error.RateGroupSourceAnchor;
        if (rules.shared_nax_pair and (res.hits & snax_mask) != snax_mask) return error.RateGroupSourceAnchor;
    }
    return a.dupeSentinel(u8, res.text, 0);
}

/// Sharded GEMV bodies use tile units for the resident intermediate width and origin.
/// Meta has already shifted the contiguous axis (PM gate/up or pack down).
pub fn residentBody(a: std.mem.Allocator, body: []const u8, rules: ResidentRules) ![:0]u8 {
    return patchResidentBody(a, body, rules, false);
}

pub fn residentPrefillMid(a: std.mem.Allocator, body: []const u8) ![:0]u8 {
    const patched = try replaceEvery(a, body, "(size_t)eid * (size_t)(ODIM) + base", "(size_t)eid * (size_t)OT_STRIDE + OT_LO + base");
    defer a.free(patched);
    return a.dupeSentinel(u8, patched, 0);
}

const OLD_G2_SELECT_LR =
    \\uint members[GROUP];
    \\#pragma clang loop unroll(full)
    \\for (uint j = 0u; j < uint(GROUP); j++) members[j] = first;
    \\uint rank = 0u;
    \\uint m = 0u;
    \\for (uint i = 0u; i < NW; i++) {
    \\  const bool hit = i * 32u + lane < grp_nslots && uint(slots[i * 32u + lane]) == eid;
    \\  const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\  const uint below = first >= (i + 1u) * 32u ? 0xffffffffu : (first <= i * 32u ? 0u : (1u << (first - i * 32u)) - 1u);
    \\  rank += popcount(word & below);
    \\  if (first < (i + 1u) * 32u && rank % uint(GROUP) != 0u) return;
    \\  uint rem = word & ~below;
    \\  while (rem != 0u && m < uint(GROUP)) {
    \\    const uint at = i * 32u + ctz(rem);
    \\    if constexpr (uint(GROUP) == 2u) {
    \\      if (m == 0u) members[0] = at; else members[1] = at;
    \\    } else {
    \\      members[m] = at;
    \\    }
    \\    m++;
    \\    rem &= rem - 1u;
    \\  }
    \\  if (m == uint(GROUP)) break;
    \\}
    \\if (rank % uint(GROUP) != 0u) return;
;

const OLD_G2_SELECT_REG =
    \\uint2 members = uint2(first);
    \\uint rank = 0u;
    \\uint m = 1u;
    \\for (uint i = 0u; i < NW; i++) {
    \\  const bool hit = i * 32u + lane != first && i * 32u + lane < grp_nslots && uint(slots[i * 32u + lane]) == eid;
    \\  const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\  const uint below = first >= (i + 1u) * 32u ? 0xffffffffu : (first <= i * 32u ? 0u : (1u << (first - i * 32u)) - 1u);
    \\  rank += popcount(word & below);
    \\  if (first < (i + 1u) * 32u && rank % uint(GROUP) != 0u) return;
    \\  uint rem = word & ~below;
    \\  while (rem != 0u && m < uint(GROUP)) {
    \\    const uint at = i * 32u + ctz(rem);
    \\    members[1] = at;
    \\    m++;
    \\    rem &= rem - 1u;
    \\  }
    \\  if (m == uint(GROUP)) break;
    \\}
    \\if (rank % uint(GROUP) != 0u) return;
;

const SELECT_G2_BODY =
    \\uint m = 1u;
    \\{
    \\  const uint first_w = first >> 5u;
    \\  const uint fb = first & 31u;
    \\  uint parity = 0u;
    \\  for (uint i = 0u; i < first_w; i++) {
    \\    const bool hit = uint(slots[i * 32u + lane]) == eid;
    \\    parity ^= uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\  }
    \\  {
    \\    const uint s_idx = first_w * 32u + lane;
    \\    const bool hit = (s_idx < grp_nslots) && (uint(slots[s_idx]) == eid);
    \\    const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\    const uint below = (1u << fb) - 1u;
    \\    if ((popcount(parity ^ (word & below)) & 1u) != 0u) return;
    \\    const uint rem = word & ~(below | (1u << fb));
    \\    if (rem != 0u) {
    \\      members[1] = first_w * 32u + ctz(rem);
    \\      m = 2u;
    \\    }
    \\  }
    \\  if (m == 1u) {
    \\    for (uint i = first_w + 1u; i < NW; i++) {
    \\      const uint s_idx = i * 32u + lane;
    \\      const bool hit = (s_idx < grp_nslots) && (uint(slots[s_idx]) == eid);
    \\      const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\      if (word != 0u) {
    \\        members[1] = i * 32u + ctz(word);
    \\        m = 2u;
    \\        break;
    \\      }
    \\    }
    \\  }
    \\}
;

const NEW_G2_SELECT_LR =
    \\uint members[GROUP];
    \\members[0] = first;
    \\if constexpr (uint(GROUP) == 2u) members[1] = first;
    \\
++ SELECT_G2_BODY;

const NEW_G2_SELECT_REG =
    \\uint2 members = uint2(first);
    \\
++ SELECT_G2_BODY;

const OLD_LR_PARTIAL_DECL = "threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];";
const NEW_LR_PARTIAL_DECL = "constexpr uint PLANE = 16u * OTPT_CAP * uint(GROUP);\nalignas(16) threadgroup float partial[4u * PLANE];";
const OLD_LR_REDUCE_M1 =
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint t = lid; t < 16u * uint(OTPT) * m; t += 128u) {
    \\  const uint j = t / (16u * uint(OTPT));
    \\  const uint o = (t >> 4u) % uint(OTPT);
    \\  const uint e = t & 15u;
    \\  const uint mj = members[0];
    \\  float sum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < SGS; g++) {
    \\    sum += partial[((j * uint(OTPT) + o) * SGS + g) * 16u + e];
    \\  }
    \\  y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e] = (trellis_out(sum));
    \\}
;
const NEW_LR_REDUCE_M1 =
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < 4u * uint(OTPT)) {
    \\  const uint o = lane >> 2u;
    \\  const uint q = lane & 3u;
    \\  const uint mj = members[0];
    \\  const threadgroup float4 *p4 = (const threadgroup float4 *)(partial + o * 16u + q * 4u);
    \\  float4 sum = float4(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < SGS; g++) sum += p4[g * (PLANE / 4u)];
    \\  *(device float4 *)(y + (size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));
    \\}
;
const OLD_LR_REDUCE_M2 =
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint t = lid; t < 16u * uint(OTPT) * m; t += 128u) {
    \\  const uint j = t / (16u * uint(OTPT));
    \\  const uint o = (t >> 4u) % uint(OTPT);
    \\  const uint e = t & 15u;
    \\  const uint mj = (j == 0u ? members[0] : members[1]);
    \\  float sum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < SGS; g++) {
    \\    sum += partial[((j * uint(OTPT) + o) * SGS + g) * 16u + e];
    \\  }
    \\  y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e] = (trellis_out(sum));
    \\}
;
const NEW_LR_REDUCE_M2 =
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < 8u * uint(OTPT)) {
    \\  const uint to = lane >> 2u;
    \\  const uint j = (uint(OTPT) == 1u) ? to : (uint(OTPT) == 2u ? (to >> 1u) : (to / uint(OTPT)));
    \\  const uint o = (uint(OTPT) == 1u) ? 0u : (uint(OTPT) == 2u ? (to & 1u) : (to % uint(OTPT)));
    \\  const uint q = lane & 3u;
    \\  const uint mj = (j == 0u ? members[0] : members[1]);
    \\  const threadgroup float4 *p4 = (const threadgroup float4 *)(partial + to * 16u + q * 4u);
    \\  float4 sum = float4(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < SGS; g++) sum += p4[g * (PLANE / 4u)];
    \\  *(device float4 *)(y + (size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));
    \\}
;

/// Ballot-parity G2 member selection: accumulates XOR parity before `first >> 5u`, single `popcount`
/// at `first`'s word, and scans forward without `below` masking for `members[1]`.
/// `match_lr` is true only on the JIT `group == 2` lowreg path where `OLD_G2_SELECT_LR` is known to be `GROUP == 2`.
fn rewriteG2Select(a: std.mem.Allocator, text: []const u8, comptime match_lr: bool) ![]u8 {
    if (std.mem.indexOf(u8, text, OLD_G2_SELECT_REG) != null) {
        return replaceOnce(a, text, OLD_G2_SELECT_REG, NEW_G2_SELECT_REG);
    }
    if (match_lr and std.mem.indexOf(u8, text, OLD_G2_SELECT_LR) != null) {
        return replaceOnce(a, text, OLD_G2_SELECT_LR, NEW_G2_SELECT_LR);
    }
    return a.dupe(u8, text);
}

/// Contiguous `sg * PLANE + to * 16 + pcol` partial layout + `float4` SG-0 reduce and `float4` device stores
/// for `pair_prepared_g2_lr` (`SGS = 4u`, `proj` split across `grid.z`).
fn rewriteG2LrPartials(a: std.mem.Allocator, text: []const u8) ![:0]u8 {
    if (std.mem.indexOf(u8, text, OLD_LR_PARTIAL_DECL) == null or
        std.mem.indexOf(u8, text, OLD_LR_REDUCE_M1) == null or
        std.mem.indexOf(u8, text, OLD_LR_REDUCE_M2) == null)
    {
        return a.dupeSentinel(u8, text, 0);
    }
    const r0 = try replaceOnce(a, text, OLD_LR_PARTIAL_DECL, NEW_LR_PARTIAL_DECL);
    defer a.free(r0);
    const r1 = try replaceEvery(a, r0, "partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol]", "partial[sg * PLANE + (j * uint(OTPT) + o) * 16u + pcol]");
    defer a.free(r1);
    const r2 = try replaceEvery(a, r1, "partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol + 8u]", "partial[sg * PLANE + (j * uint(OTPT) + o) * 16u + pcol + 8u]");
    defer a.free(r2);
    const r3 = try replaceEvery(a, r2, OLD_LR_REDUCE_M1, NEW_LR_REDUCE_M1);
    defer a.free(r3);
    const r4 = try replaceEvery(a, r3, OLD_LR_REDUCE_M2, NEW_LR_REDUCE_M2);
    defer a.free(r4);
    return a.dupeSentinel(u8, r4, 0);
}

const OLD_SG_SUM_SCALAR = "{ const threadgroup float *pg = p + g * PLANE; sum += float4(pg[0], pg[1], pg[2], pg[3]); }";
const NEW_SG_SUM_VEC4 = "sum += *(const threadgroup float4 *)(p + g * PLANE);";
const DOWN_G0_PARTIAL_UNALIGNED = "threadgroup float partial[4 * 16 * OTPT_CAP];";
const DOWN_G0_PARTIAL_ALIGNED = "alignas(16) threadgroup float partial[4 * 16 * OTPT_CAP];";
const DOWN_G0_PARTIAL_NSG = "alignas(16) threadgroup float partial[SGS_CAP * 16u * OTPT_CAP];";
const DOWN_G0_PARTIAL_NSG_SHRUNK = "alignas(16) threadgroup float part_s[4u * 16u * OTPT_CAP], part_l[SGS_CAP * 16u * OTPT_CAP];\nthreadgroup float *partial = uint(NSG) <= 4u ? part_s : part_l;";
const DOWN_HALF4_TRAILING_BARRIER = " = half4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));\n}\nthreadgroup_barrier(mem_flags::mem_threadgroup);";
const DOWN_HALF4_NO_BARRIER = " = half4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));\n}";

/// Strips per-arm `m == 1` / `m == 2` reduce blocks (and on `pair_prepared`, the dead trailing
/// `if (proj == 0u) barrier` and pre-loop `y` select) from a `g2` (`g24SourceAlloc`) rate-case body
/// so a single unified post-switch epilogue can run once after the rate switch.
pub fn stripG2PerArmEpilogue(a: std.mem.Allocator, body: []const u8, is_pair: bool) ![]u8 {
    var cur = try a.dupe(u8, body);
    errdefer a.free(cur);

    const heads = [_][]const u8{
        "threadgroup_barrier(mem_flags::mem_threadgroup);\nif (sg == 0u && lane < 4u * uint(OTPT)) {",
        "threadgroup_barrier(mem_flags::mem_threadgroup);\nif (sg == 0u && lane < (4u * 2u) * uint(OTPT)) {",
    };
    for (heads) |head| {
        const start = std.mem.indexOf(u8, cur, head) orelse return error.RateGroupSourceAnchor;
        const brace0 = start + head.len - 1;
        var depth: usize = 0;
        var end: usize = brace0;
        while (end < cur.len) : (end += 1) {
            if (cur[end] == '{') {
                depth += 1;
            } else if (cur[end] == '}') {
                depth -= 1;
                if (depth == 0) {
                    end += 1;
                    if (end < cur.len and cur[end] == '\n') end += 1;
                    break;
                }
            }
        }
        if (depth != 0) return error.RateGroupSourceAnchor;
        const next = try std.mem.concat(a, u8, &.{ cur[0..start], cur[end..] });
        a.free(cur);
        cur = next;
    }

    const r = if (is_pair) try replaceMatched(a, cur, .{
        .{ "  device float *y = (proj == 0u) ? yg : yu;\n", "" },
        .{ "if (proj == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n", "" },
        .{ "if (tk + 2u * SGS < tk1) { wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE; }", "wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE;" },
        .{ "if (tk + 2u * SGS < tk1) { wp += 2u * SGS * kstep_w; \n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < 2u; j++) px[j] += 2u * SGS * TILE;\n }", "wp += 2u * SGS * kstep_w; px[0] += 2u * SGS * TILE; px[1] += 2u * SGS * TILE;" },
    }) else try replaceMatched(a, cur, .{
        .{ "if (tk + 2u * SGS < IT) { wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE; }", "wp += 2u * SGS * kstep_w; pp += 2u * SGS * TILE;" },
        .{ "if (tk + 2u * SGS < IT) { wp += 2u * SGS * kstep_w; \n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < 2u; j++) px[j] += 2u * SGS * TILE;\n }", "wp += 2u * SGS * kstep_w; px[0] += 2u * SGS * TILE; px[1] += 2u * SGS * TILE;" },
    });
    a.free(cur);
    return r.text;
}

/// Unified bank-conflict-free post-switch epilogue for `group == 2` mixed-rate `pair_prepared` / `down_prepared`.
/// Runs once after `switch (meta[...])` with `default: return;`, handling both `m == 1` and `m == 2`
/// in 100% bit-exact left-to-right `float4` SG-sum order.
pub fn g2UnifiedEpilogue(comptime is_pair: bool, comptime nsg: bool) []const u8 {
    const sg_sum = if (!nsg)
        \\  float4 sum = float4(0.0f);
        \\  #pragma clang loop unroll(full)
        \\  for (uint g = 0u; g < 4u; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);
        \\
    else
        \\  float4 sum = float4(0.0f);
        \\  if (SGS == 4u || SGS == 6u || SGS == 8u || SGS == 16u) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint g = 0u; g < 4u; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);
        \\    if (SGS >= 6u) {
        \\      #pragma clang loop unroll(full)
        \\      for (uint g = 4u; g < 6u; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);
        \\    }
        \\    if (SGS >= 8u) {
        \\      #pragma clang loop unroll(full)
        \\      for (uint g = 6u; g < 8u; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);
        \\    }
        \\    if (SGS == 16u) {
        \\      #pragma clang loop unroll(full)
        \\      for (uint g = 8u; g < 16u; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);
        \\    }
        \\  } else {
        \\    for (uint g = 0u; g < SGS; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);
        \\  }
        \\
    ;
    const store = if (is_pair)
        \\  device float *y = (proj == 0u) ? yg : yu;
        \\  *(device float4 *)(y + (size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));
        \\
    else
        \\  *(device half4 *)(y + (size_t)mj * (size_t)(ODIM) + (ot + o) * TILE + q * 4u) = half4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));
        \\
    ;
    return
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u && lane < 4u * m * uint(OTPT)) {
    \\  const uint to = lane >> 2u;
    \\  const uint j = (uint(OTPT) == 1u) ? to : (uint(OTPT) == 2u ? (to >> 1u) : (to / uint(OTPT)));
    \\  const uint o = (uint(OTPT) == 1u) ? 0u : (uint(OTPT) == 2u ? (to & 1u) : (to % uint(OTPT)));
    \\  const uint q = lane & 3u;
    \\  const uint mj = (j == 0u) ? members[0] : members[1];
    \\  const threadgroup float *p = partial + to * 16u + q * 4u;
    \\
    ++ sg_sum ++ store ++ "}\n";
}

/// Vectorizes `sgSumFloat4` threadgroup partial loads to aligned `float4` and drops the redundant
/// trailing barrier after `half4` stores on `down_prepared` (`g0`/`g2`/`g4`) JIT sources.
fn rewriteDownPreparedPartials(a: std.mem.Allocator, text: []const u8) ![:0]u8 {
    const r = try replaceMatched(a, text, .{
        .{ DOWN_G0_PARTIAL_UNALIGNED, DOWN_G0_PARTIAL_ALIGNED },
        .{ OLD_SG_SUM_SCALAR, NEW_SG_SUM_VEC4 },
        .{ DOWN_HALF4_TRAILING_BARRIER, DOWN_HALF4_NO_BARRIER },
    });
    defer a.free(r.text);
    return a.dupeSentinel(u8, r.text, 0);
}

/// Metallib-folded variant of `residentBody`: uses `OT_STRIDE`/`OT_LO` function constants that
/// default to 0 on TP1 so Metal PSO specialization eliminates the conditional with zero overhead.
pub fn foldResidentBody(a: std.mem.Allocator, body: []const u8, rules: ResidentRules) ![:0]u8 {
    const patched = try patchResidentBody(a, body, rules, true);
    if (rules.mixed_kind == null) return patched;
    errdefer a.free(patched);

    if (rules.mixed_kind == .pair_prepared) {
        const sel = try rewriteG2Select(a, patched, false);
        defer a.free(sel);
        const split_z = std.mem.indexOf(u8, sel, "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;") != null;
        const clean = if (split_z) try replaceMatched(a, sel, .{
            .{ "alignas(16) threadgroup float partial[SGS_CAP * 16u * OTPT_CAP * uint(GROUP)];", "alignas(16) threadgroup float part_s[4u * PLANE], part_l[SGS_CAP * PLANE];\nthreadgroup float *partial = SGS <= 4u ? part_s : part_l;" },
            .{ OLD_SG_SUM_SCALAR, NEW_SG_SUM_VEC4 },
            .{ "if (proj == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n", "" },
        }) else try replaceMatched(a, sel, .{
            .{ "alignas(16) threadgroup float partial[SGS_CAP * 16u * OTPT_CAP * uint(GROUP)];", "alignas(16) threadgroup float part_s[4u * PLANE], part_l[SGS_CAP * PLANE];\nthreadgroup float *partial = SGS <= 4u ? part_s : part_l;" },
            .{ OLD_SG_SUM_SCALAR, NEW_SG_SUM_VEC4 },
        });
        defer a.free(clean.text);
        const result = try a.dupeSentinel(u8, clean.text, 0);
        a.free(patched);
        return result;
    }
    if (rules.mixed_kind == .pair_split) return patched;

    // Stage down in the same lane order as pair. The scalar fallback uses the
    // same permutation, including the upper pair of each four-half vector.
    const decode = if (rules.mixed_kind == .down) try replaceMatched(a, patched, .{
        .{ "prepared[base + lane", "prepared[base + " ++ src_f16.LANE_ORDER_SLOT },
        .{ "const uint prow = (lane & 3u) * 2u;", "const uint prow = (lane & 3u) * 4u;" },
        .{ "const uint row2 = prow + 8u;", "const uint row2 = prow + 2u;" },
        .{ "const uint row3 = prow + 9u;", "const uint row3 = prow + 3u;" },
        .{
            "const float in0 = float(pp[u * SGS * TILE + row0]);\n" ++
                "      const float in1 = float(pp[u * SGS * TILE + row1]);\n" ++
                "      const float in2 = float(pp[u * SGS * TILE + row2]);\n" ++
                "      const float in3 = float(pp[u * SGS * TILE + row3]);\n" ++
                "      const float4 ins = float4(in0, in1, in2, in3);",
            "const float4 ins = float4(*((const threadgroup half4 *)(pp + u * SGS * TILE + prow)));",
        },
        .{ "threadgroup half prepared[4096];", "alignas(16) threadgroup half prep_s[1536], prep_l[4096];\nthreadgroup half *prepared = uint(IDIM) <= 1536u ? prep_s : prep_l;" },
        .{ "threadgroup half prepared[uint(IDIM)];", "alignas(16) threadgroup half prepared[uint(IDIM)];" },
    }) else null;
    defer if (decode) |d| a.free(d.text);
    if (decode) |d| if (d.hits != 0b0111111 and d.hits != 0b1011111) return error.RateGroupSourceAnchor;

    const sel_down = if (rules.mixed_kind == .down_prepared) try rewriteG2Select(a, if (decode) |d| d.text else patched, false) else null;
    defer if (sel_down) |sd| a.free(sd);

    // The FC selects one live allocation at PSO specialization, as in pair_split.
    const small = try replaceMatched(a, sel_down orelse if (decode) |d| d.text else patched, .{
        .{ "for (uint pj = 0u; pj < 2u; pj++) {", "#pragma clang loop unroll(full)\n    for (uint pj = 0u; pj < 2u; pj++) {" },
        .{ "alignas(16) threadgroup half prepared[7680];", "alignas(16) threadgroup half prep_s[1536], prep_l[7680];\nthreadgroup half *prepared = KSPAN <= 768u ? prep_s : prep_l;" },
        .{ DOWN_G0_PARTIAL_UNALIGNED, DOWN_G0_PARTIAL_ALIGNED },
        .{ DOWN_G0_PARTIAL_NSG, DOWN_G0_PARTIAL_NSG_SHRUNK },
        .{ "alignas(16) threadgroup float partial[SGS_CAP * 16u * OTPT_CAP * uint(GROUP)];", "alignas(16) threadgroup float part_s[4u * PLANE], part_l[SGS_CAP * PLANE];\nthreadgroup float *partial = SGS <= 4u ? part_s : part_l;" },
        .{ OLD_SG_SUM_SCALAR, NEW_SG_SUM_VEC4 },
        .{ DOWN_HALF4_TRAILING_BARRIER, DOWN_HALF4_NO_BARRIER },
    });
    defer a.free(small.text);
    if (small.hits == 0 and decode == null and sel_down == null) return patched;
    const result = try a.dupeSentinel(u8, small.text, 0);
    a.free(patched);
    return result;
}

pub fn foldResidentPrefillMid(a: std.mem.Allocator, body: []const u8) ![:0]u8 {
    const patched = try replaceEvery(a, body, "(size_t)eid * (size_t)(ODIM) + base", "(size_t)eid * (size_t)(OT_STRIDE != 0 ? OT_STRIDE : ODIM) + (size_t)OT_LO + base");
    defer a.free(patched);
    return a.dupeSentinel(u8, patched, 0);
}

/// The served pair GEMV and fused-mid down with N a constant per case of ONE switch over the layer's
/// rate classes, read per threadgroup from `meta` (a threadgroup is one slot, so the switch never
/// diverges), and the trellis at the expert's ragged offset. The pair kernel's case holds both
/// projections unrolled: a switch inside its projection loop kept the loop rolled, +40% at 21 cases.
pub fn mixedSource(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, tile_major: bool) ![:0]u8 {
    return mixedSourceNsg(alloc, kind, classes, limit, tile_major, false);
}

pub fn mixedSourceNsg(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, tile_major: bool, nsg: bool) ![:0]u8 {
    const down = kind.isDown();
    const clamped = if (kind == .down and limit != 0) try clampSwiglu(alloc, src_fused.DOWN_FUSED_SOURCE, limit) else null;
    defer if (clamped) |c| alloc.free(c);
    const raw_base: []const u8 = clamped orelse switch (kind) {
        .pair, .pair_split => src_fused.PAIR_GEMV_SOURCE,
        .down => src_fused.DOWN_FUSED_SOURCE,
        .pair_prepared => src_fused.PAIR_GEMV_PREPARED_SOURCE,
        .down_prepared => src_fused.DOWN_PREPARED_SOURCE,
    };
    const nsg_base = if (nsg) try src_fused.withNsgAlloc(alloc, raw_base) else null;
    defer if (nsg_base) |nb| alloc.free(nb);
    const base: []const u8 = nsg_base orelse raw_base;
    const d = std.mem.indexOf(u8, base, N_DECL) orelse return error.RateGroupSourceAnchor;
    const a = if (down) std.mem.indexOf(u8, base, "float acc[OTPT_CAP][4] = {};") orelse return error.RateGroupSourceAnchor else std.mem.indexOf(u8, base, PAIR_LOOP) orelse return error.RateGroupSourceAnchor;
    // The pair body ends with its projection loop; the down body runs to the end.
    const z = if (down) base.len else std.mem.lastIndexOfScalar(u8, base, '}') orelse return error.RateGroupSourceAnchor;
    if (!(d < a and a < z)) return error.RateGroupSourceAnchor;
    const old_t = if (down)
        "(const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)"
    else
        "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW)";
    const new_t = if (down) "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])" else "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";
    const located_raw = try replaceOnce(alloc, base[if (down) a else a + PAIR_LOOP.len..z], old_t, new_t);
    defer alloc.free(located_raw);
    const located = if (kind == .pair_split) blk: {
        const l0 = try replaceOnce(alloc, located_raw, "const uint xb = proj * KSPAN;", "const uint xb = 0u;");
        defer alloc.free(l0);
        const l1 = try replaceOnce(alloc, l0, "const float in0 = float(pp[u * SGS * TILE + row0]);\n        const float in1 = float(pp[u * SGS * TILE + row1]);\n        const float in2 = float(pp[u * SGS * TILE + row2]);\n        const float in3 = float(pp[u * SGS * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(pp + u * SGS * TILE + (lane & 3u) * 4u)));\n        const float in0 = in4.x;\n        const float in1 = in4.y;\n        const float in2 = in4.z;\n        const float in3 = in4.w;");
        defer alloc.free(l1);
        break :blk try replaceOnce(alloc, l1, "const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);\n      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);\n      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);\n      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);", "const float4 in4 = float4(*((const threadgroup half4 *)(prepared + xb + (tk - tk0) * TILE + (lane & 3u) * 4u)));\n      const float in0 = in4.x;\n      const float in1 = in4.y;\n      const float in2 = in4.z;\n      const float in3 = in4.w;");
    } else located_raw;
    defer if (kind == .pair_split) alloc.free(located);
    const body = if (tile_major) try retile(alloc, located) else located;
    defer if (tile_major) alloc.free(body);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    if (kind == .pair_prepared or kind == .pair_split) {
        const pre = try replaceOnce(alloc, base[0..d], "uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nuint split = uint(threadgroup_position_in_grid.z) >> 1u;");
        defer alloc.free(pre);
        try out.appendSlice(alloc, pre);
        if (kind == .pair_split) {
            const m0 = try replaceOnce(alloc, base[d + N_DECL.len .. a], "threadgroup half prepared[2u * KSPAN];", "threadgroup half4 prepared_v[KSPAN / 4u];\nthreadgroup half *prepared = (threadgroup half *)prepared_v;");
            defer alloc.free(m0);
            const m1 = try replaceOnce(alloc, m0, "for (uint pj = 0u; pj < 2u; pj++) {", "{\nconst uint pj = proj;");
            defer alloc.free(m1);
            const m2 = try replaceOnce(alloc, m1, "const uint pw = pj * KSPAN + b * 128u;", "const uint pw = b * 128u + " ++ src_f16.LANE_ORDER_SLOT ++ ";");
            defer alloc.free(m2);
            const m3 = try replaceOnce(alloc, m2, "prepared[pw + lane] = half((s0 + s2) * psc);\n      prepared[pw + lane + 32u] = half((s1 + s3) * psc);\n      prepared[pw + lane + 64u] = half((s0 - s2) * psc);\n      prepared[pw + lane + 96u] = half((s1 - s3) * psc);", "prepared[pw] = half((s0 + s2) * psc);\n      prepared[pw + 32u] = half((s1 + s3) * psc);\n      prepared[pw + 64u] = half((s0 - s2) * psc);\n      prepared[pw + 96u] = half((s1 - s3) * psc);");
            defer alloc.free(m3);
            try out.appendSlice(alloc, m3);
        } else {
            try out.appendSlice(alloc, base[d + N_DECL.len .. a]);
        }
        try out.appendSlice(alloc, "switch (meta[eid * 8u + proj]) {\n");
        var seen: [max_groups * 2]u32 = undefined;
        var n_seen: usize = 0;
        for (classes) |c| {
            for ([_]u32{ c.gate, c.up }) |n| {
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
                if (n_seen >= seen.len) return error.RateGroupSourceAnchor;
                seen[n_seen] = n;
                n_seen += 1;
                try out.print(alloc, "case {d}u: {{\n", .{n});
                try caseHead(&out, alloc, n);
                try out.appendSlice(alloc, body);
                try out.appendSlice(alloc, "\n} break;\n");
            }
        }
        try out.appendSlice(alloc, "default: break;\n}\n");
        try out.appendSlice(alloc, base[z + 1 ..]);
        const raw = try out.toOwnedSlice(alloc);
        defer alloc.free(raw);
        const guarded = try replaceOnce(alloc, raw, "const uint eid = uint(slots[slot]);", "const uint eid = uint(slots[slot]);\nif (eid >= uint(meta_shape[0]) / 8u) return;");
        defer alloc.free(guarded);
        return alloc.dupeSentinel(u8, guarded, 0);
    }
    try out.appendSlice(alloc, base[0..d]);
    try out.appendSlice(alloc, base[d + N_DECL.len .. a]);
    try out.appendSlice(alloc, if (down) "switch (meta[eid * 8u + 2u]) {\n" else "switch (meta[eid * 8u] | (meta[eid * 8u + 1u] << 8u)) {\n");
    for (classes) |c| {
        try out.print(alloc, "case {d}u: {{\n", .{c.gate | c.up << 8});
        if (down) {
            try caseHead(&out, alloc, c.gate);
            try out.appendSlice(alloc, body);
        } else for ([_]u32{ c.gate, c.up }, 0..) |n, proj| {
            try out.print(alloc, "{{\nconstexpr uint proj = {d}u;\n", .{proj});
            try caseHead(&out, alloc, n);
            try out.appendSlice(alloc, body);
            try out.appendSlice(alloc, "\n}\n");
        }
        try out.appendSlice(alloc, "\n} break;\n");
    }
    try out.appendSlice(alloc, "default: break;\n}\n");
    if (!down) try out.appendSlice(alloc, base[z + 1 ..]);
    const raw_out = try out.toOwnedSlice(alloc);
    defer alloc.free(raw_out);
    const guarded = try replaceOnce(alloc, raw_out, "const uint eid = uint(slots[slot]);", "const uint eid = uint(slots[slot]);\nif (eid >= uint(meta_shape[0]) / 8u) return;");
    defer alloc.free(guarded);
    if (kind == .down_prepared) {
        return rewriteDownPreparedPartials(alloc, guarded);
    }
    return alloc.dupeSentinel(u8, guarded, 0);
}

/// The fused mid with clamped SwiGLU after output scales: `limit > 0` caps gate pre-SiLU (`silu(min(g, L)) * clamp(u, -L, L)`),
/// `limit < 0` caps post-SiLU (`min(silu(g), -L) * clamp(u, L, -L)`).
pub fn clampSwiglu(alloc: std.mem.Allocator, src: []const u8, limit: c_int) ![]u8 {
    var out = try alloc.dupe(u8, src);
    errdefer alloc.free(out);
    if (limit > 0) {
        for ([_]u8{ 'g', 'u' }) |which| for (0..4) |k| {
            var head_buf: [32]u8 = undefined;
            const head = try std.fmt.bufPrint(&head_buf, "const float {c}{d} = ", .{ which, k });
            const at = std.mem.indexOf(u8, out, head) orelse return error.RateGroupSourceAnchor;
            const end = std.mem.indexOfScalarPos(u8, out, at, ';') orelse return error.RateGroupSourceAnchor;
            const rhs = out[at + head.len .. end];
            const wrapped = if (which == 'g')
                try std.fmt.allocPrint(alloc, "{s}min({s}, {d}.0f)", .{ head, rhs, limit })
            else
                try std.fmt.allocPrint(alloc, "{s}clamp({s}, -{d}.0f, {d}.0f)", .{ head, rhs, limit, limit });
            defer alloc.free(wrapped);
            const next = try replaceOnce(alloc, out, out[at..end], wrapped);
            alloc.free(out);
            out = next;
        };
    } else if (limit < 0) {
        const mag = @abs(limit);
        for ([_][]const u8{ "silu", "u" }) |which| for (0..4) |k| {
            var head_buf: [32]u8 = undefined;
            const head = try std.fmt.bufPrint(&head_buf, "const float {s}{d} = ", .{ which, k });
            const at = std.mem.indexOf(u8, out, head) orelse return error.RateGroupSourceAnchor;
            const end = std.mem.indexOfScalarPos(u8, out, at, ';') orelse return error.RateGroupSourceAnchor;
            const rhs = out[at + head.len .. end];
            const wrapped = if (which[0] == 's')
                try std.fmt.allocPrint(alloc, "{s}min({s}, {d}.0f)", .{ head, rhs, mag })
            else
                try std.fmt.allocPrint(alloc, "{s}clamp({s}, -{d}.0f, {d}.0f)", .{ head, rhs, mag, mag });
            defer alloc.free(wrapped);
            const next = try replaceOnce(alloc, out, out[at..end], wrapped);
            alloc.free(out);
            out = next;
        };
    }
    return out;
}

fn replaceOnce(alloc: std.mem.Allocator, src: []const u8, old: []const u8, new: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, src, old) orelse return error.RateGroupSourceAnchor;
    if (std.mem.indexOfPos(u8, src, at + old.len, old) != null) return error.RateGroupSourceAnchor;
    return std.mem.concat(alloc, u8, &.{ src[0..at], new, src[at + old.len ..] });
}

/// `base` with every `old` replaced by `new`.
fn replaceEvery(alloc: std.mem.Allocator, base: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, base, old) == null) return error.RateGroupSourceAnchor;
    const out = try alloc.alloc(u8, std.mem.replacementSize(u8, base, old, new));
    _ = std.mem.replace(u8, base, old, new, out);
    return out;
}

/// The expert-grouped prepared pair or down kernel with N a constant per case, as `mixedSource` makes the one-slot
/// kernels'. An expert's members share its rate, so the switch sits after the member selection, which reads no N.
pub fn mixedGroupedSource(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, group: c_int, tile_major: bool, snax: bool, lowreg: bool) ![:0]u8 {
    return mixedGroupedSourceNsg(alloc, kind, classes, group, tile_major, snax, lowreg, false);
}

pub fn mixedGroupedSourceNsg(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, group: c_int, tile_major: bool, snax: bool, lowreg: bool, nsg: bool) ![:0]u8 {
    const down = kind == .down_prepared;
    const raw_base = if (snax and (group == 2 or group == 4))
        (if (down)
            try src_fused.downGroupedSnaxSourceAlloc(alloc, @intCast(group))
        else
            try src_fused.pairPreparedGroupedSnaxSourceAlloc(alloc, @intCast(group)))
    else if (down)
        try src_fused.downPreparedGroupedTextAlloc(alloc, group)
    else
        try src_fused.pairPreparedGroupedTextForAlloc(alloc, group, !snax and lowreg);
    defer alloc.free(raw_base);
    const nsg_base = if (nsg) try src_fused.withNsgAlloc(alloc, raw_base) else null;
    defer if (nsg_base) |nb| alloc.free(nb);
    const sel_base = if (group == 2) try rewriteG2Select(alloc, nsg_base orelse raw_base, true) else null;
    defer if (sel_base) |sb| alloc.free(sb);
    const base: []const u8 = sel_base orelse nsg_base orelse raw_base;
    const n_decl = "constexpr uint N = uint(NHW);\nconstexpr uint PACKED_W = N / 2u;\n";
    const d = std.mem.indexOf(u8, base, n_decl) orelse return error.RateGroupSourceAnchor;
    const t = std.mem.indexOf(u8, base, "const uint prow = ") orelse return error.RateGroupSourceAnchor;
    if (d >= t) return error.RateGroupSourceAnchor;
    const old_t = "(const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N)";
    const new_t = if (down) "((const device uint *)trellis + (size_t)meta[eid * 8u + 6u])" else "((const device uint *)trellis + (size_t)meta[eid * 8u + 4u + proj])";
    const retrellis = try replaceEvery(alloc, base[t..], old_t, new_t);
    defer alloc.free(retrellis);
    const looped = if (down) retrellis else try replaceEvery(alloc, retrellis, PAIR_LOOP, "{\n");
    defer if (!down) alloc.free(looped);
    const tail = if (tile_major) try retile(alloc, looped) else looped;
    defer if (tile_major) alloc.free(tail);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, base[0..d]);
    if (!down) {
        const mid_head = try replaceOnce(alloc, base[d + n_decl.len .. t], "const uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nconst uint split = uint(threadgroup_position_in_grid.z) >> 1u;");
        defer alloc.free(mid_head);
        try out.appendSlice(alloc, mid_head);
        try out.appendSlice(alloc, "switch (meta[eid * 8u + proj]) {\n");
        var seen: [max_groups * 2]u32 = undefined;
        var n_seen: usize = 0;
        for (classes) |c| {
            for ([_]u32{ c.gate, c.up }) |n| {
                if (std.mem.indexOfScalar(u32, seen[0..n_seen], n) != null) continue;
                if (n_seen >= seen.len) return error.RateGroupSourceAnchor;
                seen[n_seen] = n;
                n_seen += 1;
                try out.print(alloc, "case {d}u: {{\n", .{n});
                try caseHead(&out, alloc, n);
                try out.appendSlice(alloc, tail);
                try out.appendSlice(alloc, "\n} break;\n");
            }
        }
        try out.appendSlice(alloc, "default: break;\n}\n");
        const raw_out = try out.toOwnedSlice(alloc);
        defer alloc.free(raw_out);
        const guarded_out = try replaceOnce(alloc, raw_out, "const uint eid = uint(slots[first]);", "const uint eid = uint(slots[first]);\nif (eid >= uint(meta_shape[0]) / 8u) return;");
        if (group == 2 and !snax and lowreg) {
            defer alloc.free(guarded_out);
            const nobar = if (std.mem.indexOf(u8, guarded_out, " = (trellis_out(sum));\n}\nthreadgroup_barrier(mem_flags::mem_threadgroup);") != null)
                try replaceEvery(alloc, guarded_out, " = (trellis_out(sum));\n}\nthreadgroup_barrier(mem_flags::mem_threadgroup);", " = (trellis_out(sum));\n}")
            else
                try alloc.dupe(u8, guarded_out);
            defer alloc.free(nobar);
            return rewriteG2LrPartials(alloc, nobar);
        }
        defer alloc.free(guarded_out);
        return alloc.dupeSentinel(u8, guarded_out, 0);
    }
    try out.appendSlice(alloc, base[d + n_decl.len .. t]);
    try out.appendSlice(alloc, "switch (meta[eid * 8u + 2u]) {\n");
    for (classes) |c| {
        try out.print(alloc, "case {d}u: {{\n", .{c.gate | c.up << 8});
        try caseHead(&out, alloc, c.gate);
        try out.appendSlice(alloc, tail);
        try out.appendSlice(alloc, "\n} break;\n");
    }
    try out.appendSlice(alloc, "default: break;\n}\n");
    const raw_down = try out.toOwnedSlice(alloc);
    defer alloc.free(raw_down);
    const guarded_down = try replaceOnce(alloc, raw_down, "const uint eid = uint(slots[first]);", "const uint eid = uint(slots[first]);\nif (eid >= uint(meta_shape[0]) / 8u) return;");
    defer alloc.free(guarded_down);
    return rewriteDownPreparedPartials(alloc, guarded_down);
}

pub fn mixedText(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, group: c_int, tile_major: bool, lowreg: bool) ![:0]u8 {
    return mixedTextNsg(alloc, kind, classes, limit, group, tile_major, lowreg, false);
}

pub fn mixedTextNsg(alloc: std.mem.Allocator, kind: Kind, classes: []const RateClass, limit: c_int, group: c_int, tile_major: bool, lowreg: bool, nsg: bool) ![:0]u8 {
    return if (group > 0) mixedGroupedSourceNsg(alloc, kind, classes, group, tile_major, false, lowreg, nsg) else mixedSourceNsg(alloc, kind, classes, limit, tile_major, nsg);
}

/// `REDUCE_FUSED_SOURCE` without `S_DOWN_NSPLIT`, used by `PREFILL_REDUCE_SOURCE` where both down planes are f16.
pub const REDUCE_FUSED_PREFILL_BASE: [:0]const u8 = REDUCE_FUSED_HEAD ++
    \\const device half *rows_in = own ? s_inner : inner;
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\float4 v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
    \\
++ REDUCE_FUSED_TAIL;

/// The finish reduce with the shared expert's down finish in one more simdgroup per threadgroup: its H128 and `svh`
/// scale, rounded to the shared chain's dtype `ST`, then the routed sum's own `T` add, in the statements of the two
/// reduces it replaces. Sums `S_DOWN_NSPLIT` k-split partials when the shared down ran on NAX.
const REDUCE_FUSED_BASE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_PLAIN ++ REDUCE_FUSED_TAIL;
const REDUCE_FUSED_STRIPED_PLAIN: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_PLAIN ++ REDUCE_TRANSFORM ++ REDUCE_STORE_STRIPED;
pub const REDUCE_FUSED_SOURCE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_VEC4 ++ REDUCE_TRANSFORM_VEC4 ++ REDUCE_STORE_STRIPED;

/// The same reduce reading the planes of the picks `part` holds (`redo[slot]` is a row of `part`, -1 where the kept plane
/// of `inner` stands): a settle that recomputed some picks sums over the kept planes and theirs, in the same order.
pub const REDUCE_FUSED_REDO_SOURCE: [:0]const u8 = REDUCE_FUSED_HEAD ++ REDUCE_LOAD_REDO ++ REDUCE_FUSED_TAIL;

pub const REDUCE_FUSED_HEAD =
    \\threadgroup float4 vals4[(uint(TOPK) + 1u) * 32u];
    \\threadgroup float *vals = (threadgroup float *)vals4;
    \\
++ REDUCE_COORDS;

const REDUCE_COORDS =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint row = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const bool own = sg >= uint(TOPK);
    \\const uint slot = own ? row : row * uint(TOPK) + sg;
    \\const device half *scale = own ? s_svh : svh;
    \\const size_t sb = own ? (size_t)base : (size_t)uint(slots[slot]) * (size_t)(ODIM) + base;
    \\
;

const REDUCE_LOAD_VEC4 =
    \\float4 v = 0.0f;
    \\const uint lane4 = uint(lane) * 4u;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base + lane4;
    \\    v += float4(float(s_inner[xbs]), float(s_inner[xbs + 1u]), float(s_inner[xbs + 2u]), float(s_inner[xbs + 3u]));
    \\  }
    \\} else {
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base + lane4;
    \\  v = float4(*(const device half4 *)(inner + xb));
    \\}
    \\
;

const REDUCE_LOAD_PLAIN =
    \\float4 v = 0.0f;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base;
    \\    v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));
    \\  }
    \\} else {
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
    \\}
    \\
;

const REDUCE_LOAD_REDO =
    \\float4 v = 0.0f;
    \\if (own) {
    \\  for (uint sp = 0u; sp < uint(S_DOWN_NSPLIT); sp++) {
    \\    const size_t xbs = ((size_t)slot * uint(S_DOWN_NSPLIT) + sp) * (size_t)(ODIM) + base;
    \\    v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));
    \\  }
    \\} else {
    \\  const int at = redo[slot];
    \\  const device half *rows_in = at >= 0 ? part : inner;
    \\  const size_t xb = (size_t)(at >= 0 ? uint(at) : slot) * (size_t)(ODIM) + base;
    \\  v = float4(float(rows_in[xb + lane]), float(rows_in[xb + lane + 32u]), float(rows_in[xb + lane + 64u]), float(rows_in[xb + lane + 96u]));
    \\}
    \\
;

pub const REDUCE_FUSED_TAIL = REDUCE_TRANSFORM ++ REDUCE_STORE;
const REDUCE_TRANSFORM_VEC4 = REDUCE_BUTTERFLY_VEC4 ++
    \\vals4[sg * 32u + uint(lane)] = (v * scv) * sv;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
;

const REDUCE_BUTTERFLY_VEC4 =
    \\const float scv = 0.08838834764831845f;
    \\const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float4 sv = float4(*(const device half4 *)(scale + sb + lane4));
    \\
;

const REDUCE_TRANSFORM =
    \\const float scv = 0.08838834764831845f;
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\vals[sg * 128u + lane] = (s0 + s2) * scv * float(scale[sb + lane]);
    \\vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(scale[sb + lane + 32u]);
    \\vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(scale[sb + lane + 64u]);
    \\vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(scale[sb + lane + 96u]);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
;

const REDUCE_STORE_STRIPED =
    \\if (TOPK == 6 && ODIM == 5120) {
    \\  if (sg < 4u) {
    \\    const uint col = sg * 32u + lane;
    \\    float routed = 0.0f;
    \\    for (uint k = 0u; k < uint(TOPK); k++) {
    \\      const float weight = sc[row * uint(TOPK) + k];
    \\      if (weight != 0.0f) routed += vals[k * 128u + col] * weight;
    \\    }
    \\    float shared = 0.0f;
    \\    shared += vals[uint(TOPK) * 128u + col] * unit[0];
    \\    y[(size_t)row * uint(ODIM) + base + col] = OutT(float(T(routed)) + float(ST(shared)));
    \\  }
    \\} else
    \\
++ REDUCE_STORE;

const REDUCE_STORE =
    \\if (sg == 0u) {
    \\  float a0 = 0.0f;
    \\  float a1 = 0.0f;
    \\  float a2 = 0.0f;
    \\  float a3 = 0.0f;
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    if (w != 0.0f) {
    \\      a0 += vals[k * 128u + lane] * w;
    \\      a1 += vals[k * 128u + lane + 32u] * w;
    \\      a2 += vals[k * 128u + lane + 64u] * w;
    \\      a3 += vals[k * 128u + lane + 96u] * w;
    \\    }
    \\  }
    \\  const float w1 = float(unit[0]);
    \\  float b0 = 0.0f;
    \\  float b1 = 0.0f;
    \\  float b2 = 0.0f;
    \\  float b3 = 0.0f;
    \\  b0 += vals[uint(TOPK) * 128u + lane] * w1;
    \\  b1 += vals[uint(TOPK) * 128u + lane + 32u] * w1;
    \\  b2 += vals[uint(TOPK) * 128u + lane + 64u] * w1;
    \\  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;
    \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\  y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));
    \\  y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));
    \\  y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));
    \\  y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));
    \\}
;

/// Stage 16 picks at a time in 8 KiB, with consecutive lanes in separate banks.
/// SG 0 consumes picks in order. The next batch waits for it before reusing vals.
pub const REDUCE_EXPAND_SOURCE: [:0]const u8 =
    \\threadgroup float vals[16u * 128u];
    \\
++ REDUCE_COORDS ++ REDUCE_LOAD_VEC4 ++ REDUCE_BUTTERFLY_VEC4 ++
    \\const float4 value = (v * scv) * sv;
    \\float4 a = 0.0f, b = 0.0f;
    \\for (uint first = 0u; first <= uint(TOPK); first += 16u) {
    \\  if (first != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg >= first && sg < first + 16u) {
    \\    const uint d = (sg - first) * 128u + lane;
    \\    vals[d] = value.x;
    \\    vals[d + 32u] = value.y;
    \\    vals[d + 64u] = value.z;
    \\    vals[d + 96u] = value.w;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg == 0u) {
    \\    for (uint k = first; k < min(first + 16u, uint(TOPK)); k++) {
    \\      const float w = sc[row * uint(TOPK) + k];
    \\      const uint d = (k - first) * 128u + lane;
    \\      if (w != 0.0f) a += float4(vals[d], vals[d + 32u], vals[d + 64u], vals[d + 96u]) * w;
    \\    }
    \\    if (uint(TOPK) < first + 16u) {
    \\      const uint d = (uint(TOPK) - first) * 128u + lane;
    \\      b += float4(vals[d], vals[d + 32u], vals[d + 64u], vals[d + 96u]) * unit[0];
    \\    }
    \\  }
    \\}
    \\if (sg == 0u) {
    \\#pragma clang fp contract(off)
    \\  float4 yv;
    \\  for (uint i = 0u; i < 4u; i++) yv[i] = float(XT(T(float(T(a[i])) + float(ST(b[i])))));
    \\  const size_t xo = (size_t)row * 4u * uint(ODIM) + base + lane4;
    \\  const float4 pv = *(const device float4 *)(post + row * 4u);
    \\  float4 x[4], c[4];
    \\  #pragma unroll
    \\  for (uint j = 0u; j < 4u; j++) {
    \\    x[j] = as_type<float4>(as_type<uint4>(float4(*(const device vec<XT, 4> *)(x1 + xo + j * uint(ODIM)))) & 0xFFFFE000u);
    \\    c[j] = as_type<float4>(as_type<uint4>(*(const device float4 *)(comb + row * 16u + j * 4u)) & 0xFFFFE000u);
    \\  }
    \\  #pragma unroll
    \\  for (uint k = 0u; k < 4u; k++) {
    \\    const float4 mix = (c[0][k] * x[0] + c[1][k] * x[1]) + (c[2][k] * x[2] + c[3][k] * x[3]);
    \\    *(device vec<XT, 4> *)(y + xo + k * uint(ODIM)) = vec<XT, 4>(pv[k] * yv + mix);
    \\  }
    \\}
;

/// Only the routed input changes on replay. Keep the queued reduction and expand order.
pub fn expandRedo(comptime source: []const u8) [:0]const u8 {
    return src_f16.metalReplaceFound(source,
        \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base + lane4;
        \\  v = float4(*(const device half4 *)(inner + xb));
    ,
        \\  const int at = redo[slot];
        \\  const device half *planes = at >= 0 ? part : inner;
        \\  const size_t xb = (size_t)(at >= 0 ? uint(at) : slot) * uint(ODIM) + base + lane4;
        \\  v = float4(*(const device half4 *)(planes + xb));
    );
}

pub const REDUCE_EXPAND_FP32_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        REDUCE_EXPAND_SOURCE,
        "x[j] = as_type<float4>(as_type<uint4>(float4(*(const device vec<XT, 4> *)(x1 + xo + j * uint(ODIM)))) & 0xFFFFE000u);",
        "x[j] = float4(*(const device vec<XT, 4> *)(x1 + xo + j * uint(ODIM)));",
    ),
    "c[j] = as_type<float4>(as_type<uint4>(*(const device float4 *)(comb + row * 16u + j * 4u)) & 0xFFFFE000u);",
    "c[j] = *(const device float4 *)(comb + row * 16u + j * 4u);",
);

/// The stream operands the scalar LoRA expand reads, loaded by the simdgroup that stores it before the other simdgroups finish.
const REDUCE_EXPAND_PREFETCH: [:0]const u8 =
    \\float pxv[4][4];
    \\float pcb[16];
    \\float ppost[4];
    \\if (sg == 0u) {
    \\  const size_t pxo = (size_t)row * 4u * (size_t)(ODIM) + base;
    \\  for (uint u = 0u; u < 4u; u++) {
    \\    for (uint j = 0u; j < 4u; j++) pxv[u][j] = as_type<float>(as_type<uint>(float(x1[pxo + j * uint(ODIM) + lane + 32u * u])) & 0xFFFFE000u);
    \\  }
    \\  for (uint i = 0u; i < 16u; i++) pcb[i] = as_type<float>(as_type<uint>(comb[row * 16u + i]) & 0xFFFFE000u);
    \\  for (uint k = 0u; k < 4u; k++) ppost[k] = post[row * 4u + k];
    \\}
    \\
;

/// The four-copy stream the reduce's sums feed (`[rows, 4, ODIM]`, element type XT): out copy k of a column is
/// `post[k] * y + ((c0 * x0 + c1 * x1) + (c2 * x2 + c3 * x3))` with `c = comb[j, k]`, the products of mantissa-truncated
/// (10 bits) operands, which is the f32 matmul of the op chain on a NAX GPU; `y` is rounded to XT first, as the chain's input.
const REDUCE_EXPAND_STORE: [:0]const u8 =
    \\{
    \\#pragma clang fp contract(off)
    \\    const float yv[4] = {float(XT(T(float(T(a0)) + float(ST(b0))))), float(XT(T(float(T(a1)) + float(ST(b1))))), float(XT(T(float(T(a2)) + float(ST(b2))))), float(XT(T(float(T(a3)) + float(ST(b3)))))};
    \\    const size_t xo = (size_t)row * 4u * (size_t)(ODIM) + base;
    \\    for (uint u = 0u; u < 4u; u++) {
    \\      for (uint k = 0u; k < 4u; k++) {
    \\        float p[4];
    \\        for (uint j = 0u; j < 4u; j++) p[j] = pcb[j * 4u + k] * pxv[u][j];
    \\        y[xo + k * uint(ODIM) + lane + 32u * u] = XT(ppost[k] * yv[u] + ((p[0] + p[1]) + (p[2] + p[3])));
    \\      }
    \\    }
    \\}
;

const REDUCE_EXPAND_LORA_BASE: [:0]const u8 = src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(src_f16.metalReplaceFound(REDUCE_FUSED_BASE, "const float scv = 0.08838834764831845f;", REDUCE_EXPAND_PREFETCH ++ "const float scv = 0.08838834764831845f;"), "y[yb + lane] = OutT(float(T(a0)) + float(ST(b0)));", REDUCE_EXPAND_STORE), "y[yb + lane + 32u] = OutT(float(T(a1)) + float(ST(b1)));", ""), "y[yb + lane + 64u] = OutT(float(T(a2)) + float(ST(b2)));", ""), "y[yb + lane + 96u] = OutT(float(T(a3)) + float(ST(b3)));", "");

const REDUCE_LORA_MACROS: [:0]const u8 =
    \\#ifdef SUSHI_METALLIB
    \\#define SH_LD_SI(p, idx) ((SI_DT == SUSHI_DT_F16) ? float(((const device half *)(p))[idx]) : ((const device float *)(p))[idx])
    \\#define SH_LD_W(p, idx) ((WT_DT == SUSHI_DT_BF16) ? float(((const device bfloat16_t *)(p))[idx]) : ((const device float *)(p))[idx])
    \\#else
    \\#define SH_LD_SI(p, idx) float((p)[idx])
    \\#define SH_LD_W(p, idx) float((p)[idx])
    \\#endif
    \\
;

const REDUCE_LORA_STRIPED: [:0]const u8 =
    \\    if (scale_d != 0.0f) {
    \\#pragma clang fp contract(off)
    \\      float d = 0.0f;
    \\      const size_t mr = (size_t)row * (size_t)uint(rd);
    \\      for (uint k0 = 0u; k0 < uint(rd); k0 += 32u) {
    \\        const float mv_lane = (k0 + lane < uint(rd)) ? mid_d[mr + k0 + lane] : 0.0f;
    \\        const uint ck = min(32u, uint(rd) - k0);
    \\        for (uint k = 0u; k < ck; k++) {
    \\          const float mv = simd_shuffle(mv_lane, ushort(k));
    \\          d += mv * SH_LD_W(b_d, (size_t)(k0 + k) * (size_t)(ODIM) + base + col);
    \\        }
    \\      }
    \\      const float dv = scale_d * d;
    \\      if ((lora_flags & 1) != 0) {
    \\        shared = (dv == 0.0f) ? float(ST(shared)) : float(ST(float(ST(shared)) + float(ST(dv))));
    \\      } else {
    \\        shared = float(ST(shared + dv));
    \\      }
    \\    }
    \\
;

const REDUCE_LORA_B4: [:0]const u8 =
    \\  if (scale_d != 0.0f) {
    \\#pragma clang fp contract(off)
    \\    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    \\    const size_t mr = (size_t)row * (size_t)uint(rd);
    \\    for (uint k0 = 0u; k0 < uint(rd); k0 += 32u) {
    \\      const float mv_lane = (k0 + lane < uint(rd)) ? mid_d[mr + k0 + lane] : 0.0f;
    \\      const uint ck = min(32u, uint(rd) - k0);
    \\      for (uint k = 0u; k < ck; k++) {
    \\        const float mv = simd_shuffle(mv_lane, ushort(k));
    \\        const size_t br = (size_t)(k0 + k) * (size_t)(ODIM) + base;
    \\        d0 += mv * SH_LD_W(b_d, br + lane);
    \\        d1 += mv * SH_LD_W(b_d, br + lane + 32u);
    \\        d2 += mv * SH_LD_W(b_d, br + lane + 64u);
    \\        d3 += mv * SH_LD_W(b_d, br + lane + 96u);
    \\      }
    \\    }
    \\    const float dv0 = scale_d * d0;
    \\    const float dv1 = scale_d * d1;
    \\    const float dv2 = scale_d * d2;
    \\    const float dv3 = scale_d * d3;
    \\    if ((lora_flags & 1) != 0) {
    \\      b0 = (dv0 == 0.0f) ? float(ST(b0)) : float(ST(float(ST(b0)) + float(ST(dv0))));
    \\      b1 = (dv1 == 0.0f) ? float(ST(b1)) : float(ST(float(ST(b1)) + float(ST(dv1))));
    \\      b2 = (dv2 == 0.0f) ? float(ST(b2)) : float(ST(float(ST(b2)) + float(ST(dv2))));
    \\      b3 = (dv3 == 0.0f) ? float(ST(b3)) : float(ST(float(ST(b3)) + float(ST(dv3))));
    \\    } else {
    \\      b0 = float(ST(b0 + dv0));
    \\      b1 = float(ST(b1 + dv1));
    \\      b2 = float(ST(b2 + dv2));
    \\      b3 = float(ST(b3 + dv3));
    \\    }
    \\  }
    \\
;

const REDUCE_SI_OLD = "v += float4(float(s_inner[xbs + lane]), float(s_inner[xbs + lane + 32u]), float(s_inner[xbs + lane + 64u]), float(s_inner[xbs + lane + 96u]));";
const REDUCE_SI_NEW = "v += float4(SH_LD_SI(s_inner, xbs + lane), SH_LD_SI(s_inner, xbs + lane + 32u), SH_LD_SI(s_inner, xbs + lane + 64u), SH_LD_SI(s_inner, xbs + lane + 96u));";

/// `REDUCE_FUSED_SOURCE` with shared down-projection LoRA delta (`mid_d @ b_d`, `.trainer`/`.sushi` rounding)
/// applied in registers before rounding the shared output to `ST` and adding to the routed sum.
pub const REDUCE_FUSED_LORA_SOURCE: [:0]const u8 = REDUCE_LORA_MACROS ++ src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        src_f16.metalReplaceFound(REDUCE_FUSED_STRIPED_PLAIN, REDUCE_SI_OLD, REDUCE_SI_NEW),
        "    shared += vals[uint(TOPK) * 128u + col] * unit[0];\n",
        "    shared += vals[uint(TOPK) * 128u + col] * unit[0];\n" ++ REDUCE_LORA_STRIPED,
    ),
    "  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;\n",
    "  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;\n" ++ REDUCE_LORA_B4,
) ++ "\n#undef SH_LD_SI\n#undef SH_LD_W\n";

/// `REDUCE_EXPAND_SOURCE` with shared down-projection LoRA delta applied in registers before HC expand.
pub const REDUCE_EXPAND_LORA_SOURCE: [:0]const u8 = REDUCE_LORA_MACROS ++ src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(REDUCE_EXPAND_LORA_BASE, REDUCE_SI_OLD, REDUCE_SI_NEW),
    "  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;\n",
    "  b3 += vals[uint(TOPK) * 128u + lane + 96u] * w1;\n" ++ REDUCE_LORA_B4,
) ++ "\n#undef SH_LD_SI\n#undef SH_LD_W\n";

/// Shared-expert mid stage (32 threads / 128 cols) with fused gate/up LoRA up-add (`.trainer`/`.sushi`
/// 0-ULP matching `loop_ops.loraUpPairSwigluStacked`), clamped SwiGLU, optional bf16 `sact` write for down
/// LoRA (`(flags & 4) != 0`), and `suhd` + H128 preparation for the down GEMV (`LANE_ORDER_SLOT` for SIMD,
/// linear for NAX).
pub fn sharedMidLoraSource(comptime shared_nax: bool) [:0]const u8 {
    const load_g = if (shared_nax)
        \\float4 v = float4(0.0f, 0.0f, 0.0f, 0.0f);
        \\for (uint sp = 0u; sp < uint(NSPLIT); sp++) {
        \\  const size_t xb = ((size_t)row * uint(NSPLIT) + sp) * (size_t)(IDIM) + base;
        \\  v += float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
        \\}
        \\
    else
        \\const size_t xb = (size_t)row * (size_t)(IDIM) + base;
        \\float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
        \\
    ;
    const load_u = if (shared_nax)
        \\v = float4(0.0f, 0.0f, 0.0f, 0.0f);
        \\for (uint sp = 0u; sp < uint(NSPLIT); sp++) {
        \\  const size_t xbu = ((size_t)row * uint(NSPLIT) + sp) * (size_t)(IDIM) + base;
        \\  v += float4(float(iu[xbu + lane]), float(iu[xbu + lane + 32u]), float(iu[xbu + lane + 64u]), float(iu[xbu + lane + 96u]));
        \\}
        \\
    else
        \\v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
        \\
    ;
    const store_slot = if (shared_nax) "lane" else src_f16.LANE_ORDER_SLOT;
    return
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint row = uint(threadgroup_position_in_grid.y);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const float sc = 0.08838834764831845f;
    \\
    ++ load_g ++
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(v.x, bit);
        \\  const float p1 = simd_shuffle_xor(v.y, bit);
        \\  const float p2 = simd_shuffle_xor(v.z, bit);
        \\  const float p3 = simd_shuffle_xor(v.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  v.x = lower ? v.x + p0 : p0 - v.x;
        \\  v.y = lower ? v.y + p1 : p1 - v.y;
        \\  v.z = lower ? v.z + p2 : p2 - v.z;
        \\  v.w = lower ? v.w + p3 : p3 - v.w;
        \\}
        \\float s0 = v.x + v.y;
        \\float s1 = v.x - v.y;
        \\float s2 = v.z + v.w;
        \\float s3 = v.z - v.w;
        \\const float bg0 = (s0 + s2) * sc * float(svhg[base + lane]);
        \\const float bg1 = (s1 + s3) * sc * float(svhg[base + lane + 32u]);
        \\const float bg2 = (s0 - s2) * sc * float(svhg[base + lane + 64u]);
        \\const float bg3 = (s1 - s3) * sc * float(svhg[base + lane + 96u]);
        \\
    ++ load_u ++
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(v.x, bit);
        \\  const float p1 = simd_shuffle_xor(v.y, bit);
        \\  const float p2 = simd_shuffle_xor(v.z, bit);
        \\  const float p3 = simd_shuffle_xor(v.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  v.x = lower ? v.x + p0 : p0 - v.x;
        \\  v.y = lower ? v.y + p1 : p1 - v.y;
        \\  v.z = lower ? v.z + p2 : p2 - v.z;
        \\  v.w = lower ? v.w + p3 : p3 - v.w;
        \\}
        \\s0 = v.x + v.y;
        \\s1 = v.x - v.y;
        \\s2 = v.z + v.w;
        \\s3 = v.z - v.w;
        \\const float bu0 = (s0 + s2) * sc * float(svhu[base + lane]);
        \\const float bu1 = (s1 + s3) * sc * float(svhu[base + lane + 32u]);
        \\const float bu2 = (s0 - s2) * sc * float(svhu[base + lane + 64u]);
        \\const float bu3 = (s1 - s3) * sc * float(svhu[base + lane + 96u]);
        \\float h0, h1, h2, h3;
        \\{
        \\#pragma clang fp contract(off)
        \\  const uint mg_stride = uint(mg_pack) & 0xFFFFu;
        \\  const uint mg_off = uint(mg_pack) >> 16u;
        \\  const uint mu_stride = uint(mu_pack) & 0xFFFFu;
        \\  const uint mu_off = uint(mu_pack) >> 16u;
        \\  const uint rg = uint(r_pack) & 0xFFFFu;
        \\  const uint ru = uint(r_pack) >> 16u;
        \\#ifdef SUSHI_METALLIB
        \\#define SH_LD_W(p, idx) ((WT_DT == SUSHI_DT_BF16) ? float(((const device bfloat16_t *)(p))[idx]) : ((const device float *)(p))[idx])
        \\#else
        \\#define SH_LD_W(p, idx) float((p)[idx])
        \\#endif
        \\  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        \\  if (scale_g != 0.0f) {
        \\    const size_t mr = (size_t)row * (size_t)mg_stride + (size_t)mg_off;
        \\    for (uint k0 = 0u; k0 < rg; k0 += 32u) {
        \\      const float mv_lane = (k0 + lane < rg) ? mid_g[mr + k0 + lane] : 0.0f;
        \\      const uint ck = min(32u, rg - k0);
        \\      for (uint k = 0u; k < ck; k++) {
        \\        const float mv = simd_shuffle(mv_lane, ushort(k));
        \\        const size_t br = (size_t)(k0 + k) * (size_t)(IDIM) + base;
        \\        ag0 += mv * SH_LD_W(b_g, br + lane);
        \\        ag1 += mv * SH_LD_W(b_g, br + lane + 32u);
        \\        ag2 += mv * SH_LD_W(b_g, br + lane + 64u);
        \\        ag3 += mv * SH_LD_W(b_g, br + lane + 96u);
        \\      }
        \\    }
        \\  }
        \\  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        \\  if (scale_u != 0.0f) {
        \\    const size_t mr = (size_t)row * (size_t)mu_stride + (size_t)mu_off;
        \\    for (uint k0 = 0u; k0 < ru; k0 += 32u) {
        \\      const float mv_lane = (k0 + lane < ru) ? mid_u[mr + k0 + lane] : 0.0f;
        \\      const uint ck = min(32u, ru - k0);
        \\      for (uint k = 0u; k < ck; k++) {
        \\        const float mv = simd_shuffle(mv_lane, ushort(k));
        \\        const size_t br = (size_t)(k0 + k) * (size_t)(IDIM) + base;
        \\        au0 += mv * SH_LD_W(b_u, br + lane);
        \\        au1 += mv * SH_LD_W(b_u, br + lane + 32u);
        \\        au2 += mv * SH_LD_W(b_u, br + lane + 64u);
        \\        au3 += mv * SH_LD_W(b_u, br + lane + 96u);
        \\      }
        \\    }
        \\  }
        \\#undef SH_LD_W
        \\  const bool sushi_g = (flags & 1) != 0;
        \\  const bool sushi_u = (flags & 2) != 0;
        \\  float g0, g1, g2, g3;
        \\  if (scale_g == 0.0f) {
        \\    g0 = float(bfloat16_t(bg0)); g1 = float(bfloat16_t(bg1));
        \\    g2 = float(bfloat16_t(bg2)); g3 = float(bfloat16_t(bg3));
        \\  } else if (sushi_g) {
        \\    const float dg0 = scale_g * ag0, dg1 = scale_g * ag1, dg2 = scale_g * ag2, dg3 = scale_g * ag3;
        \\    g0 = (dg0 == 0.0f) ? float(bfloat16_t(bg0)) : float(bfloat16_t(float(bfloat16_t(bg0)) + float(bfloat16_t(dg0))));
        \\    g1 = (dg1 == 0.0f) ? float(bfloat16_t(bg1)) : float(bfloat16_t(float(bfloat16_t(bg1)) + float(bfloat16_t(dg1))));
        \\    g2 = (dg2 == 0.0f) ? float(bfloat16_t(bg2)) : float(bfloat16_t(float(bfloat16_t(bg2)) + float(bfloat16_t(dg2))));
        \\    g3 = (dg3 == 0.0f) ? float(bfloat16_t(bg3)) : float(bfloat16_t(float(bfloat16_t(bg3)) + float(bfloat16_t(dg3))));
        \\  } else {
        \\    g0 = float(bfloat16_t(bg0 + scale_g * ag0));
        \\    g1 = float(bfloat16_t(bg1 + scale_g * ag1));
        \\    g2 = float(bfloat16_t(bg2 + scale_g * ag2));
        \\    g3 = float(bfloat16_t(bg3 + scale_g * ag3));
        \\  }
        \\  float u0, u1, u2, u3;
        \\  if (scale_u == 0.0f) {
        \\    u0 = float(bfloat16_t(bu0)); u1 = float(bfloat16_t(bu1));
        \\    u2 = float(bfloat16_t(bu2)); u3 = float(bfloat16_t(bu3));
        \\  } else if (sushi_u) {
        \\    const float du0 = scale_u * au0, du1 = scale_u * au1, du2 = scale_u * au2, du3 = scale_u * au3;
        \\    u0 = (du0 == 0.0f) ? float(bfloat16_t(bu0)) : float(bfloat16_t(float(bfloat16_t(bu0)) + float(bfloat16_t(du0))));
        \\    u1 = (du1 == 0.0f) ? float(bfloat16_t(bu1)) : float(bfloat16_t(float(bfloat16_t(bu1)) + float(bfloat16_t(du1))));
        \\    u2 = (du2 == 0.0f) ? float(bfloat16_t(bu2)) : float(bfloat16_t(float(bfloat16_t(bu2)) + float(bfloat16_t(du2))));
        \\    u3 = (du3 == 0.0f) ? float(bfloat16_t(bu3)) : float(bfloat16_t(float(bfloat16_t(bu3)) + float(bfloat16_t(du3))));
        \\  } else {
        \\    u0 = float(bfloat16_t(bu0 + scale_u * au0));
        \\    u1 = float(bfloat16_t(bu1 + scale_u * au1));
        \\    u2 = float(bfloat16_t(bu2 + scale_u * au2));
        \\    u3 = float(bfloat16_t(bu3 + scale_u * au3));
        \\  }
        \\  if (CLAMP_LIMIT > 0 && CLAMP_LIMIT <= 128) {
        \\    const float lim = float(CLAMP_LIMIT);
        \\    g0 = metal::isnan(g0) ? g0 : (g0 < lim ? g0 : lim);
        \\    g1 = metal::isnan(g1) ? g1 : (g1 < lim ? g1 : lim);
        \\    g2 = metal::isnan(g2) ? g2 : (g2 < lim ? g2 : lim);
        \\    g3 = metal::isnan(g3) ? g3 : (g3 < lim ? g3 : lim);
        \\    u0 = metal::isnan(u0) ? u0 : (u0 > -lim ? u0 : -lim);
        \\    u0 = metal::isnan(u0) ? u0 : (u0 < lim ? u0 : lim);
        \\    u1 = metal::isnan(u1) ? u1 : (u1 > -lim ? u1 : -lim);
        \\    u1 = metal::isnan(u1) ? u1 : (u1 < lim ? u1 : lim);
        \\    u2 = metal::isnan(u2) ? u2 : (u2 > -lim ? u2 : -lim);
        \\    u2 = metal::isnan(u2) ? u2 : (u2 < lim ? u2 : lim);
        \\    u3 = metal::isnan(u3) ? u3 : (u3 > -lim ? u3 : -lim);
        \\    u3 = metal::isnan(u3) ? u3 : (u3 < lim ? u3 : lim);
        \\  }
        \\  const float ysig0 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g0)));
        \\  const float ysig1 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g1)));
        \\  const float ysig2 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g2)));
        \\  const float ysig3 = 1.0f / (1.0f + metal::precise::exp(metal::abs(g3)));
        \\  const float sig0 = (g0 < 0.0f) ? ysig0 : (1.0f - ysig0);
        \\  const float sig1 = (g1 < 0.0f) ? ysig1 : (1.0f - ysig1);
        \\  const float sig2 = (g2 < 0.0f) ? ysig2 : (1.0f - ysig2);
        \\  const float sig3 = (g3 < 0.0f) ? ysig3 : (1.0f - ysig3);
        \\  float silu0 = g0 * sig0;
        \\  float silu1 = g1 * sig1;
        \\  float silu2 = g2 * sig2;
        \\  float silu3 = g3 * sig3;
        \\  if (CLAMP_LIMIT > 256) {
        \\    const float plim = float(CLAMP_LIMIT - 256);
        \\    silu0 = metal::isnan(silu0) ? silu0 : (silu0 < plim ? silu0 : plim);
        \\    silu1 = metal::isnan(silu1) ? silu1 : (silu1 < plim ? silu1 : plim);
        \\    silu2 = metal::isnan(silu2) ? silu2 : (silu2 < plim ? silu2 : plim);
        \\    silu3 = metal::isnan(silu3) ? silu3 : (silu3 < plim ? silu3 : plim);
        \\    u0 = metal::isnan(u0) ? u0 : (u0 > -plim ? u0 : -plim);
        \\    u0 = metal::isnan(u0) ? u0 : (u0 < plim ? u0 : plim);
        \\    u1 = metal::isnan(u1) ? u1 : (u1 > -plim ? u1 : -plim);
        \\    u1 = metal::isnan(u1) ? u1 : (u1 < plim ? u1 : plim);
        \\    u2 = metal::isnan(u2) ? u2 : (u2 > -plim ? u2 : -plim);
        \\    u2 = metal::isnan(u2) ? u2 : (u2 < plim ? u2 : plim);
        \\    u3 = metal::isnan(u3) ? u3 : (u3 > -plim ? u3 : -plim);
        \\    u3 = metal::isnan(u3) ? u3 : (u3 < plim ? u3 : plim);
        \\  }
        \\  const bfloat16_t a0 = bfloat16_t(silu0 * u0);
        \\  const bfloat16_t a1 = bfloat16_t(silu1 * u1);
        \\  const bfloat16_t a2 = bfloat16_t(silu2 * u2);
        \\  const bfloat16_t a3 = bfloat16_t(silu3 * u3);
        \\  if ((flags & 4) != 0) {
        \\    const size_t ab = (size_t)row * (size_t)(IDIM) + base;
        \\    sact[ab + lane] = a0;
        \\    sact[ab + lane + 32u] = a1;
        \\    sact[ab + lane + 64u] = a2;
        \\    sact[ab + lane + 96u] = a3;
        \\  }
        \\  h0 = float(a0);
        \\  h1 = float(a1);
        \\  h2 = float(a2);
        \\  h3 = float(a3);
        \\}
        \\v = float4(h0 * float(suhd[base + lane]), h1 * float(suhd[base + lane + 32u]), h2 * float(suhd[base + lane + 64u]), h3 * float(suhd[base + lane + 96u]));
        \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\  const float p0 = simd_shuffle_xor(v.x, bit);
        \\  const float p1 = simd_shuffle_xor(v.y, bit);
        \\  const float p2 = simd_shuffle_xor(v.z, bit);
        \\  const float p3 = simd_shuffle_xor(v.w, bit);
        \\  const bool lower = (lane & bit) == 0u;
        \\  v.x = lower ? v.x + p0 : p0 - v.x;
        \\  v.y = lower ? v.y + p1 : p1 - v.y;
        \\  v.z = lower ? v.z + p2 : p2 - v.z;
        \\  v.w = lower ? v.w + p3 : p3 - v.w;
        \\}
        \\s0 = v.x + v.y;
        \\s1 = v.x - v.y;
        \\s2 = v.z + v.w;
        \\s3 = v.z - v.w;
        \\const size_t pb = (size_t)row * (size_t)(IDIM) + base + 
    ++ store_slot ++
        \\;
        \\prepared[pb] = half((s0 + s2) * sc);
        \\prepared[pb + 32u] = half((s1 + s3) * sc);
        \\prepared[pb + 64u] = half((s0 - s2) * sc);
        \\prepared[pb + 96u] = half((s1 - s3) * sc);
    ;
}

pub const SHARED_MID_LORA_SOURCE: [:0]const u8 = sharedMidLoraSource(false);
pub const SHARED_MID_LORA_SNAX_SOURCE: [:0]const u8 = sharedMidLoraSource(true);

/// One threadgroup (a thread per expert) builds the window table with one segment per group, group g
/// at `g * C + base_g` with room for `C + E_g` windows (C windows of all rows, plus one partial window
/// per expert), the inverse sort order, and each sorted row's expert index inside its group.
pub const GROUP_WINDOW_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint tg = uint(threadgroup_position_in_grid.x);
    \\const uint n = uint(count[0]), groups = uint(count[1]), experts = uint(threads_per_threadgroup.x);
    \\const uint idx = tg * experts + tid;
    \\if (idx < n) {
    \\  inverse[uint(order[idx])] = idx;
    \\  const uint eid = uint(eids[idx]);
    \\  local[idx] = eid < experts ? meta[eid * 8u + 7u] : 0u;
    \\}
    \\if (tg != 0u) return;
    \\const uint C = (n + uint(WIN) - 1u) / uint(WIN);
    \\const uint capacity = groups * C + experts;
    \\threadgroup uint counts[MAX_EXPERTS];
    \\for (uint i = tid; i < capacity; i += experts) { starts[i] = 0u; nlives[i] = 0u; }
    \\uint lo = 0u, hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) < tid) lo = m + 1u; else hi = m; }
    \\const uint first = lo;
    \\hi = n;
    \\while (lo < hi) { uint m = (lo + hi) >> 1u; if (uint(eids[m]) <= tid) lo = m + 1u; else hi = m; }
    \\const uint length = lo - first;
    \\counts[tid] = (length + uint(WIN) - 1u) / uint(WIN);
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\const uint group_first = tid - meta[tid * 8u + 7u];
    \\uint offset = meta[tid * 8u + 3u] * C + group_first;
    \\for (uint e = group_first; e < tid; e++) offset += counts[e];
    \\for (uint i = 0u; i < counts[tid]; i++) {
    \\  starts[offset + i] = first + i * uint(WIN);
    \\  nlives[offset + i] = min(uint(WIN), length - i * uint(WIN));
    \\}
;

/// Pass 1 of the GPU counting sort for `experts <= PREFILL_MAX_EXPERTS`: each block of slots accumulates a
/// per-expert histogram in threadgroup memory (`experts` bucket collects any out-of-range sentinel).
pub const SORT_HIST_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint chunk = params[3];
    \\const uint stride = experts + 1u;
    \\threadgroup atomic_uint h[513];
    \\for (uint i = tid; i < stride; i += 256u) atomic_store_explicit(&h[i], 0u, memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint lo = b * chunk;
    \\const uint hi = min(lo + chunk, n);
    \\for (uint i = lo + tid; i < hi; i += 256u) {
    \\  const uint eid = uint(slots[i]);
    \\  const uint key = eid < experts ? eid : experts;
    \\  atomic_fetch_add_explicit(&h[key], 1u, memory_order_relaxed);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = tid; i < stride; i += 256u) {
    \\  hist[b * stride + i] = atomic_load_explicit(&h[i], memory_order_relaxed);
    \\}
;

/// Pass 2: scans per-block histograms into per-block scatter offsets and builds the per-group `(starts, nlives)`
/// window table in one 512-thread threadgroup using two-level simdgroup prefix sums.
pub const SORT_SCAN_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint nblocks = params[2];
    \\const uint groups = params[3];
    \\const uint win = params[4];
    \\const uint stride = experts + 1u;
    \\const uint C = (n + win - 1u) / win;
    \\const uint capacity = groups * C + experts;
    \\for (uint i = tid; i < capacity; i += 512u) { starts[i] = 0u; nlives[i] = 0u; }
    \\uint tot = 0u;
    \\if (tid < experts) {
    \\  for (uint b = 0u; b < nblocks; b++) {
    \\    const uint c = hist[b * stride + tid];
    \\    offsets[b * stride + tid] = tot;
    \\    tot += c;
    \\  }
    \\}
    \\const uint my_len = (tid < experts) ? tot : 0u;
    \\const uint my_wc = (tid < experts) ? ((my_len + win - 1u) / win) : 0u;
    \\const uint ex_len = simd_prefix_exclusive_sum(my_len);
    \\const uint ex_wc = simd_prefix_exclusive_sum(my_wc);
    \\threadgroup uint sg_len[16];
    \\threadgroup uint sg_wc[16];
    \\threadgroup uint wprefix[512];
    \\threadgroup uint total_valid[1];
    \\if (lane == 31u) {
    \\  sg_len[sg] = ex_len + my_len;
    \\  sg_wc[sg] = ex_wc + my_wc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const uint vl = (lane < 16u) ? sg_len[lane] : 0u;
    \\  const uint sl = simd_prefix_exclusive_sum(vl);
    \\  if (lane < 16u) sg_len[lane] = sl;
    \\  if (lane == 15u) total_valid[0] = sl + vl;
    \\  const uint vw = (lane < 16u) ? sg_wc[lane] : 0u;
    \\  const uint sw = simd_prefix_exclusive_sum(vw);
    \\  if (lane < 16u) sg_wc[lane] = sw;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint first = sg_len[sg] + ex_len;
    \\wprefix[tid] = sg_wc[sg] + ex_wc;
    \\threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    \\if (tid < experts) {
    \\  for (uint b = 0u; b < nblocks; b++) offsets[b * stride + tid] += first;
    \\  const uint group_first = tid - meta[tid * 8u + 7u];
    \\  const uint woff = meta[tid * 8u + 3u] * C + group_first + (wprefix[tid] - wprefix[group_first]);
    \\  for (uint i = 0u; i < my_wc; i++) {
    \\    starts[woff + i] = first + i * win;
    \\    nlives[woff + i] = min(win, my_len - i * win);
    \\  }
    \\}
    \\if (tid == 0u) {
    \\  uint acc = total_valid[0];
    \\  for (uint b = 0u; b < nblocks; b++) {
    \\    const uint c = hist[b * stride + experts];
    \\    offsets[b * stride + experts] = acc;
    \\    acc += c;
    \\  }
    \\}
;

/// Pass 3: scatters `(sorted, order, inverse, local)` in parallel across blocks using per-block offsets.
pub const SORT_SCATTER_SOURCE: [:0]const u8 =
    \\const uint tid = uint(thread_index_in_threadgroup);
    \\const uint b = uint(threadgroup_position_in_grid.x);
    \\const uint n = params[0];
    \\const uint experts = params[1];
    \\const uint chunk = params[3];
    \\const uint stride = experts + 1u;
    \\threadgroup atomic_uint off[513];
    \\for (uint i = tid; i < stride; i += 256u) atomic_store_explicit(&off[i], offsets[b * stride + i], memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint lo = b * chunk;
    \\const uint hi = min(lo + chunk, n);
    \\for (uint i = lo + tid; i < hi; i += 256u) {
    \\  const uint eid = uint(slots[i]);
    \\  const uint key = eid < experts ? eid : experts;
    \\  const uint pos = atomic_fetch_add_explicit(&off[key], 1u, memory_order_relaxed);
    \\  sorted[pos] = eid;
    \\  order[pos] = int(i);
    \\  inverse[i] = pos;
    \\  local[pos] = eid < experts ? meta[eid * 8u + 7u] : 0u;
    \\}
;

/// Planes a combine dispatch reads at most: Metal binds 31 buffers.
pub const COMBINE_PLANES: usize = 24;

/// Each sorted row of `planes` (group `first + i`'s GEMM output, valid on its own rows only), or of
/// `prev` for a row of a group before `first`.
pub fn combineSource(alloc: std.mem.Allocator, planes: usize, chained: bool) ![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc,
        \\const uint i = thread_position_in_grid.x;
        \\const uint row = thread_position_in_grid.y;
        \\if (i >= uint(DIM) / 4u) return;
        \\const uint eid = uint(eids[row]);
        \\if (eid >= uint(meta_shape[0]) / 8u) return;
        \\const uint g = meta[eid * 8u + 3u];
        \\const size_t at = (size_t)row * (uint(DIM) / 4u) + i;
        \\
    );
    if (chained) try out.appendSlice(alloc, "if (g < uint(FIRST)) { ((device half4 *)y)[at] = ((const device half4 *)prev)[at]; return; }\n");
    try out.appendSlice(alloc, "switch (g - uint(FIRST)) {\n");
    for (0..planes) |p| try out.print(alloc, "case {d}u: ((device half4 *)y)[at] = ((const device half4 *)p{d})[at]; break;\n", .{ p, p });
    try out.appendSlice(alloc, "default: break;\n}\n");
    return out.toOwnedSliceSentinel(alloc, 0);
}

/// Assigns `ptr` the plane `name{pg}`: the first plane, then one override per further group.
fn planePick(comptime ptr: []const u8, comptime name: []const u8) []const u8 {
    comptime var out: []const u8 = ptr ++ " = " ++ name ++ "0;\n";
    inline for (1..DIRECT_PLANES) |i| {
        const k = std.fmt.comptimePrint("{d}", .{i});
        out = out ++ "if (pg == " ++ k ++ "u) " ++ ptr ++ " = " ++ name ++ k ++ ";\n";
    }
    return out;
}

fn planeNames(comptime name: []const u8) [DIRECT_PLANES][*:0]const u8 {
    comptime var out: [DIRECT_PLANES][*:0]const u8 = undefined;
    inline for (&out, 0..) |*o, i| o.* = std.fmt.comptimePrint("{s}{d}", .{ name, i });
    return out;
}

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `TOKEN_PAIR_PREPARE_SOURCE` caching `suhg`/`suhu` across
/// consecutive sorted slots of the same expert; bit-exact with the 1-row body.
const PREFILL_PAIR_PREP_BASE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(suhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    shg = float4(float(suhg[sb + lane]), float(suhg[sb + lane + 32u]), float(suhg[sb + lane + 64u]), float(suhg[sb + lane + 96u]));
    \\    shu = float4(float(suhu[sb + lane]), float(suhu[sb + lane + 32u]), float(suhu[sb + lane + 64u]), float(suhu[sb + lane + 96u]));
    \\  }
    \\  const uint orig = uint(order[slot]);
    \\  const uint row = orig / uint(TOPK);
    \\  const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\  const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\  const float x0 = float(x[xb + lane]);
    \\  const float x1 = float(x[xb + lane + 32u]);
    \\  const float x2 = float(x[xb + lane + 64u]);
    \\  const float x3 = float(x[xb + lane + 96u]);
    \\  float4 v = float4(x0 * shg.x, x1 * shg.y, x2 * shg.z, x3 * shg.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  yg[yb + lane] = half((s0 + s2) * sc);
    \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
    \\  v = float4(x0 * shu.x, x1 * shu.y, x2 * shu.z, x3 * shu.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

/// `PREFILL_PAIR_PREP_BASE` with a PSO-specialized token-order vectorized arm (`TOPK >= 65536`,
/// `slots` = unsorted slots, `order` = inverse permutation as int32): reads each token row of `x`
/// once via coalesced `vec<bfloat16_t, 4>`, applies `H_128 = H_32 (x) H_4`, and scatters coalesced
/// `half4` bursts to sorted rows. Bit-exact with `PREFILL_PAIR_PREP_BASE`.
pub const PREFILL_PAIR_PREP_SOURCE: [:0]const u8 =
    \\if (TOPK >= 65536) {
    \\  const uint topk_u = uint(TOPK & 65535);
    \\  const uint sg = uint(simdgroup_index_in_threadgroup);
    \\  const ushort lane = thread_index_in_simdgroup;
    \\  const uint row = uint(threadgroup_position_in_grid.x) * 4u + sg;
    \\  if (row >= uint(x_shape[0])) return;
    \\  const uint block = uint(threadgroup_position_in_grid.y);
    \\  const uint base = block * 128u + uint(lane) * 4u;
    \\  const float sc = 0.08838834764831845f;
    \\  using bf4 = vec<bfloat16_t, 4>;
    \\  const float4 xv = float4(*(const device bf4 *)(x + (size_t)row * (size_t)(IDIM) + base));
    \\  const uint nexp = uint(suhg_shape[0]);
    \\  for (uint k = 0u; k < topk_u; k++) {
    \\    const uint orig = row * topk_u + k;
    \\    const uint eid = uint(slots[orig]);
    \\    if (eid >= nexp) continue;
    \\    const uint slot = uint(order[orig]);
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\    {
    \\      float4 v = xv * float4(*(const device half4 *)(suhg + sb));
    \\      const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\      v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\        const float p0 = simd_shuffle_xor(v.x, bit);
    \\        const float p1 = simd_shuffle_xor(v.y, bit);
    \\        const float p2 = simd_shuffle_xor(v.z, bit);
    \\        const float p3 = simd_shuffle_xor(v.w, bit);
    \\        const bool lower = (lane & bit) == 0u;
    \\        v.x = lower ? v.x + p0 : p0 - v.x;
    \\        v.y = lower ? v.y + p1 : p1 - v.y;
    \\        v.z = lower ? v.z + p2 : p2 - v.z;
    \\        v.w = lower ? v.w + p3 : p3 - v.w;
    \\      }
    \\      *(device half4 *)(yg + yb) = half4(v * sc);
    \\    }
    \\    {
    \\      float4 v = xv * float4(*(const device half4 *)(suhu + sb));
    \\      const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\      v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\        const float p0 = simd_shuffle_xor(v.x, bit);
    \\        const float p1 = simd_shuffle_xor(v.y, bit);
    \\        const float p2 = simd_shuffle_xor(v.z, bit);
    \\        const float p3 = simd_shuffle_xor(v.w, bit);
    \\        const bool lower = (lane & bit) == 0u;
    \\        v.x = lower ? v.x + p0 : p0 - v.x;
    \\        v.y = lower ? v.y + p1 : p1 - v.y;
    \\        v.z = lower ? v.z + p2 : p2 - v.z;
    \\        v.w = lower ? v.w + p3 : p3 - v.w;
    \\      }
    \\      *(device half4 *)(yu + yb) = half4(v * sc);
    \\    }
    \\  }
    \\} else {
    \\
++ PREFILL_PAIR_PREP_BASE ++
    \\}
;

pub const SHARED_PREFILL_PREP_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(PREFILL_PAIR_PREP_BASE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");

/// `H_4` over a lane's four contiguous elements, then `H_32` across the simdgroup's lanes: the same
/// butterfly network over index bits 0..6 as the strided `H_32` then `H_4` body, so every output is bit-exact.
fn had4Net(comptime v: []const u8) []const u8 {
    return "{ const float s0 = " ++ v ++ ".x + " ++ v ++ ".y, s1 = " ++ v ++ ".x - " ++ v ++ ".y, s2 = " ++ v ++ ".z + " ++ v ++ ".w, s3 = " ++ v ++ ".z - " ++ v ++ ".w;\n" ++
        v ++ " = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3); }\n" ++
        "for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {\n" ++
        "  const float4 p = simd_shuffle_xor(" ++ v ++ ", bit);\n" ++
        "  " ++ v ++ " = ((lane & bit) == 0u) ? (" ++ v ++ " + p) : (p - " ++ v ++ ");\n" ++
        "}\n";
}

/// `H_8` over a lane's eight contiguous elements (`v0`, `v1`), then `H_16` across 16-lane halves
/// (`lanes 0..15` and `16..31` process two independent 128-element blocks in parallel): exact same
/// bit 0..6 butterfly order and floating-point operand pairs as `had4Net`, so every output is bit-exact.
fn had8Net(comptime v0: []const u8, comptime v1: []const u8) []const u8 {
    return "{ const float s0 = " ++ v0 ++ ".x + " ++ v0 ++ ".y, s1 = " ++ v0 ++ ".x - " ++ v0 ++ ".y, s2 = " ++ v0 ++ ".z + " ++ v0 ++ ".w, s3 = " ++ v0 ++ ".z - " ++ v0 ++ ".w;\n" ++
        "  " ++ v0 ++ " = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3); }\n" ++
        "{ const float s0 = " ++ v1 ++ ".x + " ++ v1 ++ ".y, s1 = " ++ v1 ++ ".x - " ++ v1 ++ ".y, s2 = " ++ v1 ++ ".z + " ++ v1 ++ ".w, s3 = " ++ v1 ++ ".z - " ++ v1 ++ ".w;\n" ++
        "  " ++ v1 ++ " = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3); }\n" ++
        "{ const float4 t = " ++ v0 ++ "; " ++ v0 ++ " = t + " ++ v1 ++ "; " ++ v1 ++ " = t - " ++ v1 ++ "; }\n" ++
        "for (ushort bit = 1u; bit <= 8u; bit <<= 1u) {\n" ++
        "  const bool lower = (lane & bit) == 0u;\n" ++
        "  const float4 p0 = simd_shuffle_xor(" ++ v0 ++ ", bit);\n" ++
        "  " ++ v0 ++ " = lower ? (" ++ v0 ++ " + p0) : (p0 - " ++ v0 ++ ");\n" ++
        "  const float4 p1 = simd_shuffle_xor(" ++ v1 ++ ", bit);\n" ++
        "  " ++ v1 ++ " = lower ? (" ++ v1 ++ " + p1) : (p1 - " ++ v1 ++ ");\n" ++
        "}\n";
}

/// `src_i8.i8QuantBlock` for the four contiguous outputs `g` of a lane: one 32-bit `char4` store, and the
/// `2^64` rescale of a tiny block taken on a simdgroup-uniform branch.
fn i8QuantStore4(
    comptime out_name: []const u8,
    comptime scale_name: []const u8,
    comptime dim: []const u8,
    comptime out_idx: []const u8,
    comptime pre_scaled_expr: []const u8,
) []const u8 {
    return "{\n" ++
        "  const float4 ga4 = metal::abs(g);\n" ++
        "  const float ga = max(max(ga4.x, ga4.y), max(ga4.z, ga4.w));\n" ++
        "  const bool fin = (simd_sum(uint(!metal::isfinite(ga))) == 0u);\n" ++
        "  const float m = simd_max(ga);\n" ++
        "  const bool pre = " ++ pre_scaled_expr ++ ";\n" ++
        "  const bool tiny = fin && !pre && (m > 0.0f) && (m < 0x1.0p-110f);\n" ++
        "  const float mu = tiny ? (m * 0x1.0p64f) : m;\n" ++
        "  const float inv = (fin && mu > 0.0f) ? (127.0f / mu) : 0.0f;\n" ++
        "  float4 gq = g;\n" ++
        "  if (tiny) gq = g * 0x1.0p64f;\n" ++
        "  *(device char4 *)(" ++ out_name ++ " + " ++ out_idx ++ ") = char4(clamp(int4(metal::rint(gq * inv)), int4(-127), int4(127)));\n" ++
        "  if (lane == 0u) {\n" ++
        "    const float st = mu * (sc / 127.0f);\n" ++
        "    " ++ scale_name ++ "[(size_t)slot * (size_t)(uint(" ++ dim ++ ") / 128u) + block] = fin ? ((mu > 0.0f && (pre || tiny)) ? -st : st) : NAN;\n" ++
        "  }\n" ++
        "}\n";
}

/// 16-lane INT8 quantize + `uint2` (`char8`, 8B) store for two independent 128-element blocks per SG
/// (`sub_lane = lane & 15u`, `block = block_x * 2u + (lane >> 4u)`). Uses order-preserving unsigned max
/// over IEEE-754 `abs(float)` bits so NaN/Inf are never dropped and finite maxima are bit-exact.
fn i8QuantStore8(
    comptime out_name: []const u8,
    comptime scale_name: []const u8,
    comptime dim: []const u8,
    comptime out_idx: []const u8,
    comptime pre_scaled_expr: []const u8,
) []const u8 {
    return "{\n" ++
        "  const uint4 b4 = max(as_type<uint4>(metal::abs(g0)), as_type<uint4>(metal::abs(g1)));\n" ++
        "  uint bits = max(max(b4.x, b4.y), max(b4.z, b4.w));\n" ++
        "  bits = max(bits, simd_shuffle_xor(bits, 1u));\n" ++
        "  bits = max(bits, simd_shuffle_xor(bits, 2u));\n" ++
        "  bits = max(bits, simd_shuffle_xor(bits, 4u));\n" ++
        "  bits = max(bits, simd_shuffle_xor(bits, 8u));\n" ++
        "  const bool fin = bits < 0x7f800000u;\n" ++
        "  const float m = as_type<float>(bits);\n" ++
        "  const bool pre = " ++ pre_scaled_expr ++ ";\n" ++
        "  const bool tiny = fin && !pre && (m > 0.0f) && (m < 0x1.0p-110f);\n" ++
        "  const float mu = tiny ? (m * 0x1.0p64f) : m;\n" ++
        "  const float inv = (fin && mu > 0.0f) ? (127.0f / mu) : 0.0f;\n" ++
        "  if (tiny) { g0 *= 0x1.0p64f; g1 *= 0x1.0p64f; }\n" ++
        "  const char4 c0 = char4(clamp(int4(metal::rint(g0 * inv)), int4(-127), int4(127)));\n" ++
        "  const char4 c1 = char4(clamp(int4(metal::rint(g1 * inv)), int4(-127), int4(127)));\n" ++
        "  *(device uint2 *)(" ++ out_name ++ " + " ++ out_idx ++ ") = uint2(as_type<uint>(c0), as_type<uint>(c1));\n" ++
        "  if (sub_lane == 0u) {\n" ++
        "    const float st = mu * (sc / 127.0f);\n" ++
        "    " ++ scale_name ++ "[(size_t)slot * (size_t)(uint(" ++ dim ++ ") / 128u) + block] = fin ? ((mu > 0.0f && (pre || tiny)) ? -st : st) : NAN;\n" ++
        "  }\n" ++
        "}\n";
}

/// One bf16 element of a pre-scaled (`2^64` up) block as `i8Load4Block` builds it, from raw bits `u` and `a = u & 0x7fff`.
fn bf16PreScaled(comptime u: []const u8, comptime a: []const u8) []const u8 {
    return "((" ++ a ++ " == 0u) ? 0.0f : ((" ++ a ++ " < 0x0080u) ? (((" ++ u ++ " & 0x8000u) ? -1.0f : 1.0f) * float(" ++ a ++ ") * 0x1.0p-69f) : as_type<float>((" ++ u ++ " + 0x2000u) << 16u)))";
}

/// Coalesced 16B (`uint4`) load of 8 bf16 activations per lane (`2` independent 128-element blocks per SG)
/// with per-block `x_pre` subnormal pre-scale detection; bit-exact with `i8Load4Block`.
fn bf16Unpack8(comptime x_ptr: []const u8, comptime row_expr: []const u8, comptime idim_expr: []const u8, comptime base_expr: []const u8) []const u8 {
    return "float4 xv0, xv1;\n" ++
        "bool x_pre;\n" ++
        "{\n" ++
        "  const uint4 xu = *(const device uint4 *)((const device ushort *)" ++ x_ptr ++ " + (size_t)(" ++ row_expr ++ ") * (size_t)(" ++ idim_expr ++ ") + " ++ base_expr ++ ");\n" ++
        "  const uint4 am = max(xu & 0x7FFFu, (xu >> 16u) & 0x7FFFu);\n" ++
        "  uint max_ab = max(max(am.x, am.y), max(am.z, am.w));\n" ++
        "  max_ab = max(max_ab, simd_shuffle_xor(max_ab, 1u));\n" ++
        "  max_ab = max(max_ab, simd_shuffle_xor(max_ab, 2u));\n" ++
        "  max_ab = max(max_ab, simd_shuffle_xor(max_ab, 4u));\n" ++
        "  max_ab = max(max_ab, simd_shuffle_xor(max_ab, 8u));\n" ++
        "  x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);\n" ++
        "  if (!x_pre) {\n" ++
        "    xv0 = as_type<float4>(uint4(xu.x << 16u, xu.x & 0xFFFF0000u, xu.y << 16u, xu.y & 0xFFFF0000u));\n" ++
        "    xv1 = as_type<float4>(uint4(xu.z << 16u, xu.z & 0xFFFF0000u, xu.w << 16u, xu.w & 0xFFFF0000u));\n" ++
        "  } else {\n" ++
        "    const uint u0 = xu.x & 0xFFFFu, u1 = xu.x >> 16u, u2 = xu.y & 0xFFFFu, u3 = xu.y >> 16u;\n" ++
        "    const uint u4 = xu.z & 0xFFFFu, u5 = xu.z >> 16u, u6 = xu.w & 0xFFFFu, u7 = xu.w >> 16u;\n" ++
        "    const uint a0 = u0 & 0x7FFFu, a1 = u1 & 0x7FFFu, a2 = u2 & 0x7FFFu, a3 = u3 & 0x7FFFu;\n" ++
        "    const uint a4 = u4 & 0x7FFFu, a5 = u5 & 0x7FFFu, a6 = u6 & 0x7FFFu, a7 = u7 & 0x7FFFu;\n" ++
        "    xv0 = float4(" ++ bf16PreScaled("u0", "a0") ++ ", " ++ bf16PreScaled("u1", "a1") ++ ", " ++ bf16PreScaled("u2", "a2") ++ ", " ++ bf16PreScaled("u3", "a3") ++ ");\n" ++
        "    xv1 = float4(" ++ bf16PreScaled("u4", "a4") ++ ", " ++ bf16PreScaled("u5", "a5") ++ ", " ++ bf16PreScaled("u6", "a6") ++ ", " ++ bf16PreScaled("u7", "a7") ++ ");\n" ++
        "  }\n" ++
        "}\n";
}

/// Shared TG-SRAM scratch prefix prepended to fused `fz_prefill_prep_i8` / `fz_prefill_prep_shared_i8`
/// bodies so the routed and shared 512-element zero-shuffle fast arms alias one 5,376 B scratch region
/// (`5,888 B` total with `tg_meta`, `<= 8 KiB` Apple10 occupancy tier) instead of Metal allocating two
/// separate copies across `if/else`. Dead-code eliminated automatically when `fast512` is not taken.
pub const FZ_PREFILL_PREP_I8_TG_PREFIX: []const u8 =
    "alignas(16) threadgroup float2 fz_tg_h[2][256];\n" ++
    "alignas(16) threadgroup uint fz_tg_max[2][4][8];\n" ++
    "threadgroup uint4 fz_tg_i8[2][32];\n";

pub fn wrapFzPrefillPrepI8Tg(a: std.mem.Allocator, body: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}{s}", .{ FZ_PREFILL_PREP_I8_TG_PREFIX, body }, 0);
}

/// One pre-scaled bf16 pair (`u_lo`, `u_hi`) packed losslessly into a `uint32`: every output of
/// `bf16PreScaled` for `a < 0x0E00` has identically zero lower 16 bits in IEEE-754 float32 (`a == 0` -> `0`,
/// subnormal `a in 1..127` has `<= 7` mantissa bits * `2^-69`, normal `(u + 0x2000) << 16`), keeping
/// 16 activations in 8 registers (`uint4 xu0, xu1`) across the `for (k)` loop.
fn bf16PackPreU32(comptime ua: []const u8, comptime ub: []const u8) []const u8 {
    const pa = bf16PreScaled(ua, "(" ++ ua ++ " & 0x7FFFu)");
    const pb = bf16PreScaled(ub, "(" ++ ub ++ " & 0x7FFFu)");
    return "((as_type<uint>(" ++ pa ++ ") >> 16u) | (as_type<uint>(" ++ pb ++ ") & 0xFFFF0000u))";
}

/// Coalesced `2 x 16B` (`uint4`) load of 16 bf16 activations per lane (`4` independent 128-element blocks
/// per SG, `8` lanes `sub = lane & 7` per block) with zero-shuffle TG-SRAM `x_pre` reduction (`fz_tg_max`).
/// Bit-exact with `i8Load4Block`.
fn bf16Load16Tg(comptime x_ptr: []const u8, comptime row_expr: []const u8, comptime idim_expr: []const u8, comptime base_expr: []const u8) []const u8 {
    return "uint4 xu0, xu1;\n" ++
        "bool x_pre;\n" ++
        "{\n" ++
        "  const size_t xoff = (size_t)(" ++ row_expr ++ ") * (size_t)(" ++ idim_expr ++ ") + " ++ base_expr ++ ";\n" ++
        "  xu0 = *(const device uint4 *)((const device ushort *)" ++ x_ptr ++ " + xoff);\n" ++
        "  xu1 = *(const device uint4 *)((const device ushort *)" ++ x_ptr ++ " + xoff + 8u);\n" ++
        "  const uint4 am = max(max(xu0 & 0x7FFFu, (xu0 >> 16u) & 0x7FFFu), max(xu1 & 0x7FFFu, (xu1 >> 16u) & 0x7FFFu));\n" ++
        "  fz_tg_max[sg][blk][sub] = max(max(am.x, am.y), max(am.z, am.w));\n" ++
        "  simdgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "  const uint4 m0 = *(const threadgroup uint4 *)(&fz_tg_max[sg][blk][0]);\n" ++
        "  const uint4 m1 = *(const threadgroup uint4 *)(&fz_tg_max[sg][blk][4]);\n" ++
        "  const uint4 mm = max(m0, m1);\n" ++
        "  const uint max_ab = max(max(mm.x, mm.y), max(mm.z, mm.w));\n" ++
        "  x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);\n" ++
        "  if (x_pre) {\n" ++
        "    const uint u0 = xu0.x & 0xFFFFu, u1 = xu0.x >> 16u, u2 = xu0.y & 0xFFFFu, u3 = xu0.y >> 16u;\n" ++
        "    const uint u4 = xu0.z & 0xFFFFu, u5 = xu0.z >> 16u, u6 = xu0.w & 0xFFFFu, u7 = xu0.w >> 16u;\n" ++
        "    const uint u8 = xu1.x & 0xFFFFu, u9 = xu1.x >> 16u, u10 = xu1.y & 0xFFFFu, u11 = xu1.y >> 16u;\n" ++
        "    const uint u12 = xu1.z & 0xFFFFu, u13 = xu1.z >> 16u, u14 = xu1.w & 0xFFFFu, u15 = xu1.w >> 16u;\n" ++
        "    xu0 = uint4(" ++ bf16PackPreU32("u0", "u1") ++ ", " ++ bf16PackPreU32("u2", "u3") ++ ", " ++ bf16PackPreU32("u4", "u5") ++ ", " ++ bf16PackPreU32("u6", "u7") ++ ");\n" ++
        "    xu1 = uint4(" ++ bf16PackPreU32("u8", "u9") ++ ", " ++ bf16PackPreU32("u10", "u11") ++ ", " ++ bf16PackPreU32("u12", "u13") ++ ", " ++ bf16PackPreU32("u14", "u15") ++ ");\n" ++
        "  }\n" ++
        "}\n";
}

/// Zero-shuffle 8-lane x 16-element `H_128` (`H_16` on bits 0..3 -> XOR-swizzled bank-balanced `float2`
/// TG transpose -> `2 x H_8` on bits 4..6 -> TG `uint4` max reduction -> `char2` TG untranspose ->
/// coalesced 16B `uint4` global store). Exact `b0..b6` butterfly order, bit-exact with `i8QuantStore4`.
fn tgHad128Quant16(
    comptime su_ptr: []const u8,
    comptime out_name: []const u8,
    comptime scale_name: []const u8,
    comptime dim_name: []const u8,
    comptime pre_expr: []const u8,
    comptime prefetch_stmt: []const u8,
    comptime preloaded: bool,
) []const u8 {
    const load_su = if (preloaded)
        "  const uint4 s0_u = su0;\n" ++
            "  const uint4 s1_u = su1;\n"
    else
        "  const uint4 s0_u = *(const device uint4 *)((const device half *)" ++ su_ptr ++ " + sb);\n" ++
            "  const uint4 s1_u = *(const device uint4 *)((const device half *)" ++ su_ptr ++ " + sb + 8u);\n";
    return "{\n" ++
        load_su ++
        "  float4 g0 = as_type<float4>(uint4(xu0.x << 16u, xu0.x & 0xFFFF0000u, xu0.y << 16u, xu0.y & 0xFFFF0000u)) * float4(as_type<half4>(s0_u.xy));\n" ++
        "  float4 g1 = as_type<float4>(uint4(xu0.z << 16u, xu0.z & 0xFFFF0000u, xu0.w << 16u, xu0.w & 0xFFFF0000u)) * float4(as_type<half4>(s0_u.zw));\n" ++
        "  { const float a0 = g0.x + g0.y, a1 = g0.x - g0.y, a2 = g0.z + g0.w, a3 = g0.z - g0.w; g0 = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3); }\n" ++
        "  { const float a0 = g1.x + g1.y, a1 = g1.x - g1.y, a2 = g1.z + g1.w, a3 = g1.z - g1.w; g1 = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3); }\n" ++
        "  { const float4 t = g0; g0 = t + g1; g1 = t - g1; }\n" ++
        "  float4 g2 = as_type<float4>(uint4(xu1.x << 16u, xu1.x & 0xFFFF0000u, xu1.y << 16u, xu1.y & 0xFFFF0000u)) * float4(as_type<half4>(s1_u.xy));\n" ++
        "  float4 g3 = as_type<float4>(uint4(xu1.z << 16u, xu1.z & 0xFFFF0000u, xu1.w << 16u, xu1.w & 0xFFFF0000u)) * float4(as_type<half4>(s1_u.zw));\n" ++
        "  { const float a0 = g2.x + g2.y, a1 = g2.x - g2.y, a2 = g2.z + g2.w, a3 = g2.z - g2.w; g2 = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3); }\n" ++
        "  { const float a0 = g3.x + g3.y, a1 = g3.x - g3.y, a2 = g3.z + g3.w, a3 = g3.z - g3.w; g3 = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3); }\n" ++
        "  { const float4 t = g2; g2 = t + g3; g3 = t - g3; }\n" ++
        "  { const float4 t = g0; g0 = t + g2; g2 = t - g2; }\n" ++
        "  { const float4 t = g1; g1 = t + g3; g3 = t - g3; }\n" ++
        "  threadgroup float2 *th = fz_tg_h[sg];\n" ++
        "  th[(0u << 5u) | (blk << 3u) | (sub ^ 0u)] = g0.xy;\n" ++
        "  th[(1u << 5u) | (blk << 3u) | (sub ^ 1u)] = g0.zw;\n" ++
        "  th[(2u << 5u) | (blk << 3u) | (sub ^ 2u)] = g1.xy;\n" ++
        "  th[(3u << 5u) | (blk << 3u) | (sub ^ 3u)] = g1.zw;\n" ++
        "  th[(4u << 5u) | (blk << 3u) | (sub ^ 4u)] = g2.xy;\n" ++
        "  th[(5u << 5u) | (blk << 3u) | (sub ^ 5u)] = g2.zw;\n" ++
        "  th[(6u << 5u) | (blk << 3u) | (sub ^ 6u)] = g3.xy;\n" ++
        "  th[(7u << 5u) | (blk << 3u) | (sub ^ 7u)] = g3.zw;\n" ++
        "  simdgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "  const uint col_base = (sub << 5u) | (blk << 3u);\n" ++
        "  float2 q0 = th[col_base | (0u ^ sub)];\n" ++
        "  float2 q1 = th[col_base | (1u ^ sub)];\n" ++
        "  { const float2 t = q0; q0 = t + q1; q1 = t - q1; }\n" ++
        "  float2 q2 = th[col_base | (2u ^ sub)];\n" ++
        "  float2 q3 = th[col_base | (3u ^ sub)];\n" ++
        "  { const float2 t = q2; q2 = t + q3; q3 = t - q3; }\n" ++
        "  { const float2 t = q0; q0 = t + q2; q2 = t - q2; }\n" ++
        "  { const float2 t = q1; q1 = t + q3; q3 = t - q3; }\n" ++
        "  float2 q4 = th[col_base | (4u ^ sub)];\n" ++
        "  float2 q5 = th[col_base | (5u ^ sub)];\n" ++
        "  { const float2 t = q4; q4 = t + q5; q5 = t - q5; }\n" ++
        "  float2 q6 = th[col_base | (6u ^ sub)];\n" ++
        "  float2 q7 = th[col_base | (7u ^ sub)];\n" ++
        "  { const float2 t = q6; q6 = t + q7; q7 = t - q7; }\n" ++
        "  { const float2 t = q4; q4 = t + q6; q6 = t - q6; }\n" ++
        "  { const float2 t = q5; q5 = t + q7; q7 = t - q7; }\n" ++
        "  { const float2 t = q0; q0 = t + q4; q4 = t - q4; }\n" ++
        "  { const float2 t = q1; q1 = t + q5; q5 = t - q5; }\n" ++
        "  { const float2 t = q2; q2 = t + q6; q6 = t - q6; }\n" ++
        "  { const float2 t = q3; q3 = t + q7; q7 = t - q7; }\n" ++
        "  uint2 um = max(as_type<uint2>(metal::abs(q0)), as_type<uint2>(metal::abs(q1)));\n" ++
        "  um = max(um, max(as_type<uint2>(metal::abs(q2)), as_type<uint2>(metal::abs(q3))));\n" ++
        "  um = max(um, max(as_type<uint2>(metal::abs(q4)), as_type<uint2>(metal::abs(q5))));\n" ++
        "  um = max(um, max(as_type<uint2>(metal::abs(q6)), as_type<uint2>(metal::abs(q7))));\n" ++
        "  fz_tg_max[sg][blk][sub] = max(um.x, um.y);\n" ++
        "  simdgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "  const uint4 m0 = *(const threadgroup uint4 *)(&fz_tg_max[sg][blk][0]);\n" ++
        "  const uint4 m1 = *(const threadgroup uint4 *)(&fz_tg_max[sg][blk][4]);\n" ++
        "  const uint4 mm = max(m0, m1);\n" ++
        "  const uint bits = max(max(mm.x, mm.y), max(mm.z, mm.w));\n" ++
        "  const bool fin = bits < 0x7f800000u;\n" ++
        "  const float m = as_type<float>(bits);\n" ++
        "  const bool pre = " ++ pre_expr ++ ";\n" ++
        "  const bool tiny = fin && !pre && (m > 0.0f) && (m < 0x1.0p-110f);\n" ++
        "  const float mu = tiny ? (m * 0x1.0p64f) : m;\n" ++
        "  const float inv = (fin && mu > 0.0f) ? (127.0f / mu) : 0.0f;\n" ++
        "  if (tiny) {\n" ++
        "    q0 *= 0x1.0p64f; q1 *= 0x1.0p64f; q2 *= 0x1.0p64f; q3 *= 0x1.0p64f;\n" ++
        "    q4 *= 0x1.0p64f; q5 *= 0x1.0p64f; q6 *= 0x1.0p64f; q7 *= 0x1.0p64f;\n" ++
        "  }\n" ++
        "  threadgroup ushort *ti = (threadgroup ushort *)fz_tg_i8[sg];\n" ++
        "  ti[(((0u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q0 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((1u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q1 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((2u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q2 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((3u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q3 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((4u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q4 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((5u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q5 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((6u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q6 * inv)), int2(-127), int2(127))));\n" ++
        "  ti[(((7u << 2u) | blk) << 3u) | sub] = as_type<ushort>(char2(clamp(int2(metal::rint(q7 * inv)), int2(-127), int2(127))));\n" ++
        prefetch_stmt ++
        "  simdgroup_barrier(mem_flags::mem_threadgroup);\n" ++
        "  *(device uint4 *)(" ++ out_name ++ " + yb) = fz_tg_i8[sg][(sub << 2u) | blk];\n" ++
        "  if (sub == 0u) {\n" ++
        "    const float st = mu * (sc / 127.0f);\n" ++
        "    " ++ scale_name ++ "[(size_t)slot * (size_t)(uint(" ++ dim_name ++ ") / 128u) + block] = fin ? ((mu > 0.0f && (pre || tiny)) ? -st : st) : NAN;\n" ++
        "  }\n" ++
        "}\n";
}

/// `PREFILL_PAIR_PREP_I8_BASE` with a PSO-specialized block-major token-order arm (`TOPK >= 65536`):
/// - when `IDIM % 512 == 0 && topk <= 32` (`2` SGs/TG, `64` threads): zero-shuffle 8-lane x 16-elem
///   TG-SRAM `H_16 x H_8` transpose (`fz_tg_h`, `fz_tg_max`, `fz_tg_i8`) + 16B `uint4` loads & stores;
/// - when `IDIM % 256 == 0 && topk <= 32` (`4` SGs/TG): `had8Net` + 16B `uint4` loads + 8B `uint2` stores.
/// Bit-exact with `PREFILL_PAIR_PREP_I8_BASE`.
pub const PREFILL_PAIR_PREP_I8_SOURCE: [:0]const u8 =
    "if (TOPK >= 65536) {\n" ++
    "  const uint topk_u = uint(TOPK & 65535);\n" ++
    "  const uint sg = uint(simdgroup_index_in_threadgroup);\n" ++
    "  const ushort lane = thread_index_in_simdgroup;\n" ++
    "  const uint block_x = uint(threadgroup_position_in_grid.x);\n" ++
    "  const float sc = 0.08838834764831845f;\n" ++
    "  const uint nexp = uint(suhg_shape[0]);\n" ++
    "  if ((uint(IDIM) & 511u) == 0u && topk_u <= 32u) {\n" ++
    "    const uint row = uint(threadgroup_position_in_grid.y) * 2u + sg;\n" ++
    "    if (row >= uint(x_shape[0])) return;\n" ++
    "    threadgroup uint2 tg_meta[2][32];\n" ++
    "    if (uint(lane) < topk_u) {\n" ++
    "      const uint orig = row * topk_u + uint(lane);\n" ++
    "      tg_meta[sg][lane] = uint2(uint(slots[orig]), uint(order[orig]));\n" ++
    "    }\n" ++
    "    const uint blk = uint(lane >> 3u);\n" ++
    "    const uint sub = uint(lane & 7u);\n" ++
    "    const uint block = block_x * 4u + blk;\n" ++
    "    const uint base = block_x * 512u + uint(lane) * 16u;\n" ++
    bf16Load16Tg("x", "row", "IDIM", "base") ++
    "    for (uint k = 0u; k < topk_u; k++) {\n" ++
    "      const uint2 ms = tg_meta[sg][k];\n" ++
    "      const uint eid = ms.x;\n" ++
    "      if (eid >= nexp) continue;\n" ++
    "      const uint slot = ms.y;\n" ++
    "      const size_t sb = (size_t)eid * (size_t)(IDIM) + base;\n" ++
    "      const size_t yb = (size_t)slot * (size_t)(IDIM) + base;\n" ++
    "      uint4 su0, su1;\n" ++
    tgHad128Quant16(
        "suhg",
        "yg",
        "yg_s",
        "IDIM",
        "x_pre",
        "  su0 = *(const device uint4 *)((const device half *)suhu + sb);\n  su1 = *(const device uint4 *)((const device half *)suhu + sb + 8u);\n",
        false,
    ) ++
    tgHad128Quant16("suhu", "yu", "yu_s", "IDIM", "x_pre", "", true) ++
    "    }\n" ++
    "  } else if ((uint(IDIM) & 255u) == 0u && topk_u <= 32u) {\n" ++
    "    const uint row = uint(threadgroup_position_in_grid.y) * 4u + sg;\n" ++
    "    if (row >= uint(x_shape[0])) return;\n" ++
    "    threadgroup uint2 tg_meta[4][32];\n" ++
    "    if (uint(lane) < topk_u) {\n" ++
    "      const uint orig = row * topk_u + uint(lane);\n" ++
    "      tg_meta[sg][lane] = uint2(uint(slots[orig]), uint(order[orig]));\n" ++
    "    }\n" ++
    "    const ushort sub_lane = lane & 15u;\n" ++
    "    const uint block = block_x * 2u + uint(lane >> 4u);\n" ++
    "    const uint base = block_x * 256u + uint(lane) * 8u;\n" ++
    bf16Unpack8("x", "row", "IDIM", "base") ++
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n" ++
    "    for (uint k = 0u; k < topk_u; k++) {\n" ++
    "      const uint2 ms = tg_meta[sg][k];\n" ++
    "      const uint eid = ms.x;\n" ++
    "      if (eid >= nexp) continue;\n" ++
    "      const uint slot = ms.y;\n" ++
    "      const size_t sb = (size_t)eid * (size_t)(IDIM) + base;\n" ++
    "      const size_t yb = (size_t)slot * (size_t)(IDIM) + base;\n" ++
    "      {\n" ++
    "        const uint4 su = *(const device uint4 *)((const device half *)suhg + sb);\n" ++
    "        float4 g0 = xv0 * float4(as_type<half4>(su.xy));\n" ++
    "        float4 g1 = xv1 * float4(as_type<half4>(su.zw));\n" ++
    had8Net("g0", "g1") ++
    i8QuantStore8("yg", "yg_s", "IDIM", "yb", "x_pre") ++
    "      }\n" ++
    "      {\n" ++
    "        const uint4 su = *(const device uint4 *)((const device half *)suhu + sb);\n" ++
    "        float4 g0 = xv0 * float4(as_type<half4>(su.xy));\n" ++
    "        float4 g1 = xv1 * float4(as_type<half4>(su.zw));\n" ++
    had8Net("g0", "g1") ++
    i8QuantStore8("yu", "yu_s", "IDIM", "yb", "x_pre") ++
    "      }\n" ++
    "    }\n" ++
    "  } else {\n" ++
    "    const uint row = uint(threadgroup_position_in_grid.y) * 4u + sg;\n" ++
    "    if (row >= uint(x_shape[0])) return;\n" ++
    "    const uint block = block_x;\n" ++
    "    const uint base = block * 128u + uint(lane) * 4u;\n" ++
    "    using us4 = vec<ushort, 4>;\n" ++
    "    const uint4 u = uint4(*(const device us4 *)((const device ushort *)x + (size_t)row * (size_t)(IDIM) + base));\n" ++
    "    const uint4 a = u & 0x7FFFu;\n" ++
    "    const uint max_ab = simd_max(max(max(a.x, a.y), max(a.z, a.w)));\n" ++
    "    const bool x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);\n" ++
    "    float4 xv = as_type<float4>(u << 16u);\n" ++
    "    if (x_pre) xv = float4(" ++ bf16PreScaled("u.x", "a.x") ++ ", " ++ bf16PreScaled("u.y", "a.y") ++ ", " ++ bf16PreScaled("u.z", "a.z") ++ ", " ++ bf16PreScaled("u.w", "a.w") ++ ");\n" ++
    "    for (uint k = 0u; k < topk_u; k++) {\n" ++
    "      const uint orig = row * topk_u + k;\n" ++
    "      const uint eid = uint(slots[orig]);\n" ++
    "      if (eid >= nexp) continue;\n" ++
    "      const uint slot = uint(order[orig]);\n" ++
    "      const size_t sb = (size_t)eid * (size_t)(IDIM) + base;\n" ++
    "      const size_t yb = (size_t)slot * (size_t)(IDIM) + base;\n" ++
    "      {\n" ++
    "        float4 g = xv * float4(*(const device half4 *)(suhg + sb));\n" ++
    had4Net("g") ++
    i8QuantStore4("yg", "yg_s", "IDIM", "yb", "x_pre") ++
    "      }\n" ++
    "      {\n" ++
    "        float4 g = xv * float4(*(const device half4 *)(suhu + sb));\n" ++
    had4Net("g") ++
    i8QuantStore4("yu", "yu_s", "IDIM", "yb", "x_pre") ++
    "      }\n" ++
    "    }\n" ++
    "  }\n" ++
    "} else {\n" ++
    PREFILL_PAIR_PREP_I8_BASE ++
    "}\n";

const PREFILL_PAIR_PREP_I8_BASE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(
        src_f16.metalReplaceFound(
            PREFILL_PAIR_PREP_BASE,
            \\  const float x0 = float(x[xb + lane]);
            \\  const float x1 = float(x[xb + lane + 32u]);
            \\  const float x2 = float(x[xb + lane + 64u]);
            \\  const float x3 = float(x[xb + lane + 96u]);
        ,
            src_i8.i8Load4Block("x_pre"),
        ),
        \\  yg[yb + lane] = half((s0 + s2) * sc);
        \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
        \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
        \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
    ,
        src_i8.i8QuantBlock("yg", "yg_s", "g", "IDIM", "yb", "x_pre"),
    ),
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
,
    src_i8.i8QuantBlock("yu", "yu_s", "u", "IDIM", "yb", "x_pre"),
);

/// Shared-expert INT8 prefill prepare (1 row per SG, block-major):
/// - when `TOPK >= 65536 && IDIM % 512 == 0` (`2` SGs/TG, `64` threads): zero-shuffle 8-lane x 16-elem
///   TG-SRAM `H_16 x H_8` transpose (`fz_tg_h`, `fz_tg_max`, `fz_tg_i8`) + 16B `uint4` loads & stores;
/// - otherwise (`4` SGs/TG, `128` threads): 16B `uint4` loads + 8B `uint2` stores when `IDIM % 256 == 0`,
///   and 8B/4B vectorized ops otherwise. Bit-exact.
pub const SHARED_PREFILL_PREP_I8_SOURCE: [:0]const u8 =
    "const uint block_x = uint(threadgroup_position_in_grid.x);\n" ++
    "const uint sg = uint(simdgroup_index_in_threadgroup);\n" ++
    "const ushort lane = thread_index_in_simdgroup;\n" ++
    "const float sc = 0.08838834764831845f;\n" ++
    "if (TOPK >= 65536 && (uint(IDIM) & 511u) == 0u) {\n" ++
    "  const uint slot = uint(threadgroup_position_in_grid.y) * 2u + sg;\n" ++
    "  if (slot >= uint(slots_shape[0])) return;\n" ++
    "  const uint eid = uint(slots[slot]);\n" ++
    "  if (eid >= uint(suhg_shape[0])) return;\n" ++
    "  const uint topk_u = uint(TOPK & 65535);\n" ++
    "  const uint row = (topk_u == 1u) ? slot : (slot / topk_u);\n" ++
    "  const uint blk = uint(lane >> 3u);\n" ++
    "  const uint sub = uint(lane & 7u);\n" ++
    "  const uint block = block_x * 4u + blk;\n" ++
    "  const uint base = block_x * 512u + uint(lane) * 16u;\n" ++
    "  const size_t sb = (size_t)eid * (size_t)(IDIM) + base;\n" ++
    "  const size_t yb = (size_t)slot * (size_t)(IDIM) + base;\n" ++
    bf16Load16Tg("x", "row", "IDIM", "base") ++
    "  uint4 su0, su1;\n" ++
    tgHad128Quant16(
        "suhg",
        "yg",
        "yg_s",
        "IDIM",
        "x_pre",
        "  su0 = *(const device uint4 *)((const device half *)suhu + sb);\n  su1 = *(const device uint4 *)((const device half *)suhu + sb + 8u);\n",
        false,
    ) ++
    tgHad128Quant16("suhu", "yu", "yu_s", "IDIM", "x_pre", "", true) ++
    "} else {\n" ++
    "  const uint slot = uint(threadgroup_position_in_grid.y) * 4u + sg;\n" ++
    "  if (slot >= uint(slots_shape[0])) return;\n" ++
    "  const uint eid = uint(slots[slot]);\n" ++
    "  if (eid >= uint(suhg_shape[0])) return;\n" ++
    "  const uint row = (uint(TOPK) == 1u) ? slot : (slot / uint(TOPK));\n" ++
    "  if ((uint(IDIM) & 255u) == 0u) {\n" ++
    "    const ushort sub_lane = lane & 15u;\n" ++
    "    const uint block = block_x * 2u + uint(lane >> 4u);\n" ++
    "    const uint base = block_x * 256u + uint(lane) * 8u;\n" ++
    "    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;\n" ++
    "    const size_t yb = (size_t)slot * (size_t)(IDIM) + base;\n" ++
    bf16Unpack8("x", "row", "IDIM", "base") ++
    "    {\n" ++
    "      const uint4 su = *(const device uint4 *)((const device half *)suhg + sb);\n" ++
    "      float4 g0 = xv0 * float4(as_type<half4>(su.xy));\n" ++
    "      float4 g1 = xv1 * float4(as_type<half4>(su.zw));\n" ++
    had8Net("g0", "g1") ++
    i8QuantStore8("yg", "yg_s", "IDIM", "yb", "x_pre") ++
    "    }\n" ++
    "    {\n" ++
    "      const uint4 su = *(const device uint4 *)((const device half *)suhu + sb);\n" ++
    "      float4 g0 = xv0 * float4(as_type<half4>(su.xy));\n" ++
    "      float4 g1 = xv1 * float4(as_type<half4>(su.zw));\n" ++
    had8Net("g0", "g1") ++
    i8QuantStore8("yu", "yu_s", "IDIM", "yb", "x_pre") ++
    "    }\n" ++
    "  } else {\n" ++
    "    const uint block = block_x;\n" ++
    "    const uint base = block * 128u + uint(lane) * 4u;\n" ++
    "    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;\n" ++
    "    const size_t yb = (size_t)slot * (size_t)(IDIM) + base;\n" ++
    "    using us4 = vec<ushort, 4>;\n" ++
    "    const uint4 u = uint4(*(const device us4 *)((const device ushort *)x + (size_t)row * (size_t)(IDIM) + base));\n" ++
    "    const uint4 a = u & 0x7FFFu;\n" ++
    "    const uint max_ab = simd_max(max(max(a.x, a.y), max(a.z, a.w)));\n" ++
    "    const bool x_pre = (max_ab > 0u) && (max_ab < 0x0E00u);\n" ++
    "    float4 xv = as_type<float4>(u << 16u);\n" ++
    "    if (x_pre) xv = float4(" ++ bf16PreScaled("u.x", "a.x") ++ ", " ++ bf16PreScaled("u.y", "a.y") ++ ", " ++ bf16PreScaled("u.z", "a.z") ++ ", " ++ bf16PreScaled("u.w", "a.w") ++ ");\n" ++
    "    {\n" ++
    "      float4 g = xv * float4(*(const device half4 *)(suhg + sb));\n" ++
    had4Net("g") ++
    i8QuantStore4("yg", "yg_s", "IDIM", "yb", "x_pre") ++
    "    }\n" ++
    "    {\n" ++
    "      float4 g = xv * float4(*(const device half4 *)(suhu + sb));\n" ++
    had4Net("g") ++
    i8QuantStore4("yu", "yu_s", "IDIM", "yb", "x_pre") ++
    "    }\n" ++
    "  }\n" ++
    "}\n";

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) mid caching `svhg`/`svhu`/`suhd` and plane pointers across
/// consecutive sorted slots of the same expert.
const MID_PLANES_MULTI_BASE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\float4 shd = 0.0f;
    \\const device half *ig = ig0;
    \\const device half *iu = iu0;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(svhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const uint pg = meta[eid * 8u + 3u];
    \\
++ planePick("ig", "ig") ++ planePick("iu", "iu") ++
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    shg = float4(float(svhg[sb + lane]), float(svhg[sb + lane + 32u]), float(svhg[sb + lane + 64u]), float(svhg[sb + lane + 96u]));
    \\    shu = float4(float(svhu[sb + lane]), float(svhu[sb + lane + 32u]), float(svhu[sb + lane + 64u]), float(svhu[sb + lane + 96u]));
    \\    shd = float4(float(suhd[sb + lane]), float(suhd[sb + lane + 32u]), float(suhd[sb + lane + 64u]), float(suhd[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = (s0 + s2) * sc * shg.x;
    \\  float g1 = (s1 + s3) * sc * shg.y;
    \\  float g2 = (s0 - s2) * sc * shg.z;
    \\  float g3 = (s1 - s3) * sc * shg.w;
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = (s0 + s2) * sc * shu.x;
    \\  float u1 = (s1 + s3) * sc * shu.y;
    \\  float u2 = (s0 - s2) * sc * shu.z;
    \\  float u3 = (s1 - s3) * sc * shu.w;
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    if constexpr (CLAMP_LIMIT <= 128) {
    \\      g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\      g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\      u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    }
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  float silu0 = g0 * sig0;
    \\  float silu1 = g1 * sig1;
    \\  float silu2 = g2 * sig2;
    \\  float silu3 = g3 * sig3;
    \\  if constexpr (CLAMP_LIMIT > 256) {
    \\    const float plim = float(CLAMP_LIMIT - 256);
    \\    silu0 = min(silu0, plim); silu1 = min(silu1, plim);
    \\    silu2 = min(silu2, plim); silu3 = min(silu3, plim);
    \\    u0 = clamp(u0, -plim, plim);
    \\    u1 = clamp(u1, -plim, plim);
    \\    u2 = clamp(u2, -plim, plim);
    \\    u3 = clamp(u3, -plim, plim);
    \\  }
    \\  const float h0 = silu0 * u0;
    \\  const float h1 = silu1 * u1;
    \\  const float h2 = silu2 * u2;
    \\  const float h3 = silu3 * u3;
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

/// `MID_PLANES_MULTI_BASE` with a PSO-specialized vectorized `half4` (`H_128 = H_32 (x) H_4`) arm
/// (`CLAMP_LIMIT >= 65536`, encoded as `65536 + enc`): contiguous 8-row SG slices, coalesced `half4` I/O,
/// and single-plane bypass when `ig0 == ig1`. Bit-exact with `MID_PLANES_MULTI_BASE`.
pub const MID_PLANES_MULTI_SOURCE: [:0]const u8 =
    \\if (CLAMP_LIMIT >= 65536) {
    \\  const int lim = CLAMP_LIMIT & 65535;
    \\  const uint block = uint(threadgroup_position_in_grid.x);
    \\  const uint sg = uint(simdgroup_index_in_threadgroup);
    \\  const ushort lane = thread_index_in_simdgroup;
    \\  const uint nslots = uint(slots_shape[0]);
    \\  const uint base = block * 128u;
    \\  const uint lane4 = uint(lane) * 4u;
    \\  const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg * 8u;
    \\  const float sc = 0.08838834764831845f;
    \\  const bool multi = (ig0 != ig1);
    \\  uint prev_eid = 0xffffffffu;
    \\  half4 shg = half4(0.0h), shu = half4(0.0h), shd = half4(0.0h);
    \\  const device half *ig = ig0;
    \\  const device half *iu = iu0;
    \\  for (uint r = 0u; r < 8u; r++) {
    \\    const uint slot = slot0 + r;
    \\    if (slot >= nslots) break;
    \\    const uint eid = uint(slots[slot]);
    \\    if (eid >= uint(svhg_shape[0])) continue;
    \\    if (eid != prev_eid) {
    \\      prev_eid = eid;
    \\      if (multi) {
    \\        const uint pg = meta[eid * 8u + 3u];
    \\
++ planePick("ig", "ig") ++ planePick("iu", "iu") ++
    \\      }
    \\      const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\      shg = *(const device half4 *)(svhg + sb + lane4);
    \\      shu = *(const device half4 *)(svhu + sb + lane4);
    \\      shd = *(const device half4 *)(suhd + sb + lane4);
    \\    }
    \\    const size_t xb = (size_t)slot * (size_t)(ODIM) + base + lane4;
    \\    float4 vg = float4(*(const device half4 *)(ig + xb));
    \\    {
    \\      const float s0 = vg.x + vg.y, s1 = vg.x - vg.y, s2 = vg.z + vg.w, s3 = vg.z - vg.w;
    \\      vg = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\        const float p0 = simd_shuffle_xor(vg.x, bit);
    \\        const float p1 = simd_shuffle_xor(vg.y, bit);
    \\        const float p2 = simd_shuffle_xor(vg.z, bit);
    \\        const float p3 = simd_shuffle_xor(vg.w, bit);
    \\        const bool lower = (lane & bit) == 0u;
    \\        vg.x = lower ? vg.x + p0 : p0 - vg.x;
    \\        vg.y = lower ? vg.y + p1 : p1 - vg.y;
    \\        vg.z = lower ? vg.z + p2 : p2 - vg.z;
    \\        vg.w = lower ? vg.w + p3 : p3 - vg.w;
    \\      }
    \\    }
    \\    float4 g = vg * sc * float4(shg);
    \\    float4 vu = float4(*(const device half4 *)(iu + xb));
    \\    {
    \\      const float s0 = vu.x + vu.y, s1 = vu.x - vu.y, s2 = vu.z + vu.w, s3 = vu.z - vu.w;
    \\      vu = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\        const float p0 = simd_shuffle_xor(vu.x, bit);
    \\        const float p1 = simd_shuffle_xor(vu.y, bit);
    \\        const float p2 = simd_shuffle_xor(vu.z, bit);
    \\        const float p3 = simd_shuffle_xor(vu.w, bit);
    \\        const bool lower = (lane & bit) == 0u;
    \\        vu.x = lower ? vu.x + p0 : p0 - vu.x;
    \\        vu.y = lower ? vu.y + p1 : p1 - vu.y;
    \\        vu.z = lower ? vu.z + p2 : p2 - vu.z;
    \\        vu.w = lower ? vu.w + p3 : p3 - vu.w;
    \\      }
    \\    }
    \\    float4 u = vu * sc * float4(shu);
    \\    if (lim > 0 && lim <= 128) {
    \\      const float fl = float(lim);
    \\      g = min(g, fl);
    \\      u = clamp(u, -fl, fl);
    \\    }
    \\    const float4 ysig = 1.0f / (1.0f + exp(abs(g)));
    \\    const float4 sig = select(1.0f - ysig, ysig, g < 0.0f);
    \\    float4 silu = g * sig;
    \\    if (lim > 256) {
    \\      const float plim = float(lim - 256);
    \\      silu = min(silu, plim);
    \\      u = clamp(u, -plim, plim);
    \\    }
    \\    float4 v = (silu * u) * float4(shd);
    \\    {
    \\      const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\      v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\        const float p0 = simd_shuffle_xor(v.x, bit);
    \\        const float p1 = simd_shuffle_xor(v.y, bit);
    \\        const float p2 = simd_shuffle_xor(v.z, bit);
    \\        const float p3 = simd_shuffle_xor(v.w, bit);
    \\        const bool lower = (lane & bit) == 0u;
    \\        v.x = lower ? v.x + p0 : p0 - v.x;
    \\        v.y = lower ? v.y + p1 : p1 - v.y;
    \\        v.z = lower ? v.z + p2 : p2 - v.z;
    \\        v.w = lower ? v.w + p3 : p3 - v.w;
    \\      }
    \\    }
    \\    *(device half4 *)(yd + xb) = half4(v * sc);
    \\  }
    \\} else {
    \\
++ MID_PLANES_MULTI_BASE ++
    \\}
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) shared mid loading `svhg`/`svhu`/`suhd` once per SG.
pub const SHARED_MID_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(ig_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\const float4 shg = float4(float(svhg[base + lane]), float(svhg[base + lane + 32u]), float(svhg[base + lane + 64u]), float(svhg[base + lane + 96u]));
    \\const float4 shu = float4(float(svhu[base + lane]), float(svhu[base + lane + 32u]), float(svhu[base + lane + 64u]), float(svhu[base + lane + 96u]));
    \\const float4 shd = float4(float(suhd[base + lane]), float(suhd[base + lane + 32u]), float(suhd[base + lane + 64u]), float(suhd[base + lane + 96u]));
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = float(bfloat16_t((s0 + s2) * sc * shg.x));
    \\  float g1 = float(bfloat16_t((s1 + s3) * sc * shg.y));
    \\  float g2 = float(bfloat16_t((s0 - s2) * sc * shg.z));
    \\  float g3 = float(bfloat16_t((s1 - s3) * sc * shg.w));
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = float(bfloat16_t((s0 + s2) * sc * shu.x));
    \\  float u1 = float(bfloat16_t((s1 + s3) * sc * shu.y));
    \\  float u2 = float(bfloat16_t((s0 - s2) * sc * shu.z));
    \\  float u3 = float(bfloat16_t((s1 - s3) * sc * shu.w));
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    if constexpr (CLAMP_LIMIT <= 128) {
    \\      g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\      g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\      u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\      u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    }
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  float silu0 = g0 * sig0;
    \\  float silu1 = g1 * sig1;
    \\  float silu2 = g2 * sig2;
    \\  float silu3 = g3 * sig3;
    \\  if constexpr (CLAMP_LIMIT > 256) {
    \\    const float plim = float(CLAMP_LIMIT - 256);
    \\    silu0 = min(silu0, plim); silu1 = min(silu1, plim);
    \\    silu2 = min(silu2, plim); silu3 = min(silu3, plim);
    \\    u0 = clamp(u0, -plim, plim);
    \\    u1 = clamp(u1, -plim, plim);
    \\    u2 = clamp(u2, -plim, plim);
    \\    u3 = clamp(u3, -plim, plim);
    \\  }
    \\  const float h0 = float(bfloat16_t(silu0 * u0));
    \\  const float h1 = float(bfloat16_t(silu1 * u1));
    \\  const float h2 = float(bfloat16_t(silu2 * u2));
    \\  const float h3 = float(bfloat16_t(silu3 * u3));
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

const yd_f16_store =
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
;

/// `MID_PLANES_MULTI_SOURCE` quantizing to INT8: the vectorized arm stores a `char4` of the lane's four outputs, the
/// strided base arm the four `char`s of `i8QuantBlock`. Bit-exact with the all-base I8 mid.
pub const MID_PLANES_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(
    src_f16.metalReplaceFound(MID_PLANES_MULTI_SOURCE, yd_f16_store, src_i8.i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false")),
    "    *(device half4 *)(yd + xb) = half4(v * sc);\n",
    "    {\n    const float4 g = v;\n" ++ i8QuantStore4("yd", "yd_s", "ODIM", "xb", "false") ++ "    }\n",
);

pub const SHARED_MID_MULTI_I8_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(SHARED_MID_MULTI_SOURCE, yd_f16_store, src_i8.i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"));

/// The token prepare's own arm: reads the row's own slot, and drops the shared expert's `eid` guard.
pub const SHARED_PREPARE_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint slot = uint(threadgroup_position_in_grid.y);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\const uint row = slot / uint(TOPK);
    \\const uint base = block * 128u + uint(lane) * 4u;
    \\const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\const float sc = 0.08838834764831845f;
    \\const float4 xv = float4(float(x[xb]), float(x[xb + 1u]), float(x[xb + 2u]), float(x[xb + 3u]));
    \\{
    \\  float4 v = xv * float4(*(const device half4 *)(suhg + sb));
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\  v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  *(device half4 *)(yg + yb) = half4(v * sc);
    \\}
    \\{
    \\  float4 v = xv * float4(*(const device half4 *)(suhu + sb));
    \\  const float s0 = v.x + v.y, s1 = v.x - v.y, s2 = v.z + v.w, s3 = v.z - v.w;
    \\  v = float4(s0 + s2, s1 + s3, s0 - s2, s1 - s3);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  *(device half4 *)(yu + yb) = half4(v * sc);
    \\}
;

/// `REDUCE_FUSED_SOURCE` over a sorted down plane: the routed slot's row is `inverse[slot]`, and the sum is the f32 add
/// of the routed bf16 sum and the shared bf16 result, stored as `OutT` (`float` or `bfloat16_t`).
const PREFILL_REDUCE_SOURCE: [:0]const u8 = src_f16.metalReplaceFound(REDUCE_FUSED_PREFILL_BASE, "const size_t xb = (size_t)slot * (size_t)(ODIM) + base;", "const size_t xb = (own ? (size_t)slot : (size_t)inverse[slot]) * (size_t)(ODIM) + base;");

/// `PREFILL_REDUCE_SOURCE` reading a routed row from the plane of its rate group (`inner0..`),
/// zeroing sentinel slots (`eid >= svh_shape[0]`) so masked picks never read OOB or fold NaN.
/// When `ODIM >= 65536` (`prefillFastOn()`), runs a PSO-specialized zero-TG, zero-barrier
/// 4-row/TG vectorized `half4`/`float4` (`H_128 = H_32 (x) H_4`) arm that is bit-exact with `ODIM < 65536`.
pub const PREFILL_REDUCE_PLANES_SOURCE: [:0]const u8 = blk: {
    const with_planes = src_f16.metalReplaceFound(
        PREFILL_REDUCE_SOURCE,
        "const device half *rows_in = own ? s_inner : inner;",
        "const uint pg = own ? 0u : meta[uint(slots[slot]) * 8u + 3u];\nconst device half *inner;\n" ++ planePick("inner", "inner") ++ "const device half *rows_in = own ? s_inner : inner;",
    );
    const guard_open = src_f16.metalReplaceFound(
        with_planes,
        "const device half *scale = own ? s_svh : svh;",
        "if (own || uint(slots[slot]) < uint(svh_shape[0])) {\nconst device half *scale = own ? s_svh : svh;",
    );
    const slow_arm = src_f16.metalReplaceFound(
        guard_open,
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        \\} else {
        \\  vals[sg * 128u + lane] = 0.0f;
        \\  vals[sg * 128u + lane + 32u] = 0.0f;
        \\  vals[sg * 128u + lane + 64u] = 0.0f;
        \\  vals[sg * 128u + lane + 96u] = 0.0f;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        ,
    );
    break :blk
    \\if (ODIM >= 65536) {
    \\  const uint odim = uint(ODIM & 65535);
    \\  const uint sg = uint(simdgroup_index_in_threadgroup);
    \\  const ushort lane = thread_index_in_simdgroup;
    \\  const uint block_x = uint(threadgroup_position_in_grid.x);
    \\  const uint row = uint(threadgroup_position_in_grid.y) * 4u + sg;
    \\  if (row >= uint(s_inner_shape[0])) return;
    \\  const float scv = 0.08838834764831845f;
    \\  const uint nexp = uint(svh_shape[0]);
    \\  const bool multi = (inner0 != inner1);
    \\  const uint topk_u = uint(TOPK);
    \\  if ((odim & 255u) == 0u && topk_u <= 32u) {
    \\    const uint base = block_x * 256u + uint(lane) * 8u;
    \\    threadgroup uint4 tg_meta[4][32];
    \\    if (uint(lane) < topk_u) {
    \\      const uint slot = row * topk_u + uint(lane);
    \\      const float w0 = float(sc[slot]);
    \\      uint e0 = 0xffffffffu, inv0 = 0u, pg0 = 0u;
    \\      if (w0 != 0.0f) {
    \\        e0 = uint(slots[slot]);
    \\        if (e0 < nexp) {
    \\          inv0 = uint(inverse[slot]);
    \\          if (multi) pg0 = meta[e0 * 8u + 3u];
    \\        }
    \\      }
    \\      tg_meta[sg][lane] = uint4(as_type<uint>(w0), e0, inv0, pg0);
    \\    }
    \\    const uint4 s_in_u = *(const device uint4 *)((const device half *)s_inner + (size_t)row * (size_t)odim + base);
    \\    float4 sv0 = float4(as_type<half4>(s_in_u.xy));
    \\    float4 sv1 = float4(as_type<half4>(s_in_u.zw));
    \\
    ++ had8Net("sv0", "sv1") ++
        \\    const uint4 s_sv_u = *(const device uint4 *)((const device half *)s_svh + base);
        \\    const float u0 = float(unit[0]);
        \\    const metal::vec<ST, 4> sh0 = metal::vec<ST, 4>((sv0 * scv * float4(as_type<half4>(s_sv_u.xy))) * u0);
        \\    const metal::vec<ST, 4> sh1 = metal::vec<ST, 4>((sv1 * scv * float4(as_type<half4>(s_sv_u.zw))) * u0);
        \\    simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    float4 routed0 = float4(0.0f);
        \\    float4 routed1 = float4(0.0f);
        \\    for (uint k = 0u; k < topk_u; k++) {
        \\      const uint4 m = tg_meta[sg][k];
        \\      const float w = as_type<float>(m.x);
        \\      if (w == 0.0f) continue;
        \\      const uint eid = m.y;
        \\      if (eid >= nexp) continue;
        \\      const uint inv = m.z;
        \\      const device half *inner = inner0;
        \\      if (multi) {
        \\        const uint pg = m.w;
        \\
    ++ planePick("inner", "inner") ++
        \\      }
        \\      const size_t xb = (size_t)inv * (size_t)odim + base;
        \\      const size_t sb = (size_t)eid * (size_t)odim + base;
        \\      const uint4 in_u = *(const device uint4 *)((const device half *)inner + xb);
        \\      const uint4 sv_u = *(const device uint4 *)((const device half *)svh + sb);
        \\      float4 v0 = float4(as_type<half4>(in_u.xy));
        \\      float4 v1 = float4(as_type<half4>(in_u.zw));
        \\
    ++ had8Net("v0", "v1") ++
        \\      routed0 += (v0 * scv * float4(as_type<half4>(sv_u.xy))) * w;
        \\      routed1 += (v1 * scv * float4(as_type<half4>(sv_u.zw))) * w;
        \\    }
        \\    const metal::vec<OutT, 4> o0 = metal::vec<OutT, 4>(
        \\      OutT(float(T(routed0.x)) + float(sh0.x)),
        \\      OutT(float(T(routed0.y)) + float(sh0.y)),
        \\      OutT(float(T(routed0.z)) + float(sh0.z)),
        \\      OutT(float(T(routed0.w)) + float(sh0.w)));
        \\    const metal::vec<OutT, 4> o1 = metal::vec<OutT, 4>(
        \\      OutT(float(T(routed1.x)) + float(sh1.x)),
        \\      OutT(float(T(routed1.y)) + float(sh1.y)),
        \\      OutT(float(T(routed1.z)) + float(sh1.z)),
        \\      OutT(float(T(routed1.w)) + float(sh1.w)));
        \\    const size_t yoff = (size_t)row * (size_t)odim + base;
        \\    if constexpr (sizeof(OutT) == 2) {
        \\      *(device uint4 *)((device OutT *)y + yoff) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
        \\    } else {
        \\      *(device metal::vec<OutT, 4> *)(y + yoff) = o0;
        \\      *(device metal::vec<OutT, 4> *)(y + yoff + 4u) = o1;
        \\    }
        \\  } else {
        \\    const uint base = block_x * 128u + uint(lane) * 4u;
        \\    float4 routed = float4(0.0f);
        \\    for (uint k = 0u; k < topk_u; k++) {
        \\      const uint slot = row * topk_u + k;
        \\      const float w = float(sc[slot]);
        \\      if (w == 0.0f) continue;
        \\      const uint eid = uint(slots[slot]);
        \\      if (eid >= nexp) continue;
        \\      const device half *inner = inner0;
        \\      if (multi) {
        \\        const uint pg = meta[eid * 8u + 3u];
        \\
    ++ planePick("inner", "inner") ++
        \\      }
        \\      const size_t xb = (size_t)inverse[slot] * (size_t)odim + base;
        \\      const size_t sb = (size_t)eid * (size_t)odim + base;
        \\      float4 v = float4(*(const device half4 *)(inner + xb));
        \\
    ++ had4Net("v") ++
        \\      const float4 sv = float4(*(const device half4 *)(svh + sb));
        \\      routed += (v * scv * sv) * w;
        \\    }
        \\    float4 v = float4(*(const device half4 *)(s_inner + (size_t)row * (size_t)odim + base));
        \\
    ++ had4Net("v") ++
        \\    const float4 ssv = float4(*(const device half4 *)(s_svh + base));
        \\    const float4 shared = (v * scv * ssv) * float(unit[0]);
        \\    *(device metal::vec<OutT, 4> *)(y + (size_t)row * (size_t)odim + base) = metal::vec<OutT, 4>(
        \\      OutT(float(T(routed.x)) + float(ST(shared.x))),
        \\      OutT(float(T(routed.y)) + float(ST(shared.y))),
        \\      OutT(float(T(routed.z)) + float(ST(shared.z))),
        \\      OutT(float(T(routed.w)) + float(ST(shared.w))));
        \\  }
        \\} else {
        \\
    ++ slow_arm ++
        \\}
    ;
};

pub const MID_PLANES_INS = planeNames("ig") ++ planeNames("iu") ++ [_][*:0]const u8{ "svhg", "svhu", "suhd", "slots", "meta" };

pub const REDUCE_PLANES_INS = planeNames("inner") ++ [_][*:0]const u8{ "svh", "slots", "sc", "s_inner", "s_svh", "unit", "inverse", "meta" };

/// The `BM=64, BN=64` pair-major INT8 NAX window GEMM; see `moe_i8_bn64.zig`. Pair-major only. `IT * 2u` and `eid * IT * OT` are the spellings `src_f16.residentGemm` rewrites for banks that are a
/// slice of a larger one.
pub const MOE_GEMM_I8_BN64_SOURCE: [:0]const u8 =
    \\const bool grid_yx = (WIN & 65536) != 0;
    \\const bool grouped = (WIN & 131072) != 0;
    \\const uint max_win = uint(WIN & 65535);
    \\uint first_win = grid_yx ? uint(threadgroup_position_in_grid.x) : uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = (grid_yx ? uint(threadgroup_position_in_grid.y) : uint(threadgroup_position_in_grid.x)) * 64u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const uint dec_pair = sg >> 1u;
    \\const uint dec_k = sg & 1u;
    \\// Two 8 KiB K blocks. Each word plane maps the 32 lanes to consecutive banks.
    \\threadgroup uint bT_tg[2][4][4][4][32];
    \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\const uint stride = grid_yx ? threadgroups_per_grid.x : threadgroups_per_grid.y;
    \\const uint limit = grouped ? uint(wnlive_shape[0]) : stride;
    \\for (uint win = first_win; win < limit; win += stride) {
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > max_win) return;
    \\const uint start = wstarts[win];
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = grouped ? end : row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const uint nlive = run_end - row;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  const device uint *wp = trellis_e + ((size_t)(output_base / (2u * TILE) + dec_pair) * (size_t)IT * 2u + (size_t)dec_k * 2u) * PACKED_W;
    \\  const uint sg_row = sg * 16u;
    \\  const bool active = sg_row < nlive;
    \\  const uint row0 = run0 + sg_row;
    \\  const uint r0 = min(row0 + uint(origin.y), last_row);
    \\  const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\  const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + uint(origin.x);
    \\  const size_t xsb0 = (size_t)r0 * (size_t)KB;
    \\  const size_t xsb1 = (size_t)r1 * (size_t)KB;
    \\  float acc0 = 0.0f;
    \\  float acc1 = 0.0f;
    \\  float acc2 = 0.0f;
    \\  float acc3 = 0.0f;
    \\  float acc4 = 0.0f;
    \\  float acc5 = 0.0f;
    \\  float acc6 = 0.0f;
    \\  float acc7 = 0.0f;
    \\  float acc8 = 0.0f;
    \\  float acc9 = 0.0f;
    \\  float acc10 = 0.0f;
    \\  float acc11 = 0.0f;
    \\  float acc12 = 0.0f;
    \\  float acc13 = 0.0f;
    \\  float acc14 = 0.0f;
    \\  float acc15 = 0.0f;
    \\  float acc16 = 0.0f;
    \\  float acc17 = 0.0f;
    \\  float acc18 = 0.0f;
    \\  float acc19 = 0.0f;
    \\  float acc20 = 0.0f;
    \\  float acc21 = 0.0f;
    \\  float acc22 = 0.0f;
    \\  float acc23 = 0.0f;
    \\  float acc24 = 0.0f;
    \\  float acc25 = 0.0f;
    \\  float acc26 = 0.0f;
    \\  float acc27 = 0.0f;
    \\  float acc28 = 0.0f;
    \\  float acc29 = 0.0f;
    \\  float acc30 = 0.0f;
    \\  float acc31 = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint sub = 0u; sub < 4u; sub++) {
    \\    const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\    const uint2 t1 = nax_wfrag_i8_k<N>(wp + PACKED_W, lane, inv_sw_h);
    \\    wp += 4u * PACKED_W;
    \\    bT_tg[0][sub][sg][0][lane] = t0.x; bT_tg[0][sub][sg][1][lane] = t0.y;
    \\    bT_tg[0][sub][sg][2][lane] = t1.x; bT_tg[0][sub][sg][3][lane] = t1.y;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint kb = 0u; kb < KB; kb++) {
    \\    const uint buf = kb & 1u;
    \\    const uint nxt = buf ^ 1u;
    \\    if (kb + 1u < KB) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint2 t0 = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\        const uint2 t1 = nax_wfrag_i8_k<N>(wp + PACKED_W, lane, inv_sw_h);
    \\        wp += 4u * PACKED_W;
    \\        bT_tg[nxt][sub][sg][0][lane] = t0.x; bT_tg[nxt][sub][sg][1][lane] = t0.y;
    \\        bT_tg[nxt][sub][sg][2][lane] = t1.x; bT_tg[nxt][sub][sg][3][lane] = t1.y;
    \\      }
    \\    }
    \\    if (active) {
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT0 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      auto cT1 = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint k_off = kb * 128u + sub * 32u;
    \\        ap[0] = *(const device uint *)(x0 + k_off);
    \\        ap[1] = *(const device uint *)(x1 + k_off);
    \\        ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\        ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\        bp[0] = bT_tg[buf][sub][0][0][lane]; bp[1] = bT_tg[buf][sub][0][1][lane];
    \\        bp[2] = bT_tg[buf][sub][0][2][lane]; bp[3] = bT_tg[buf][sub][0][3][lane];
    \\        bp[4] = bT_tg[buf][sub][1][0][lane]; bp[5] = bT_tg[buf][sub][1][1][lane];
    \\        bp[6] = bT_tg[buf][sub][1][2][lane]; bp[7] = bT_tg[buf][sub][1][3][lane];
    \\        if (sub == 0u) op_mul.run(left, right, cT0);
    \\        else op_acc.run(left, right, cT0);
    \\        bp[0] = bT_tg[buf][sub][2][0][lane]; bp[1] = bT_tg[buf][sub][2][1][lane];
    \\        bp[2] = bT_tg[buf][sub][2][2][lane]; bp[3] = bT_tg[buf][sub][2][3][lane];
    \\        bp[4] = bT_tg[buf][sub][3][0][lane]; bp[5] = bT_tg[buf][sub][3][1][lane];
    \\        bp[6] = bT_tg[buf][sub][3][2][lane]; bp[7] = bT_tg[buf][sub][3][3][lane];
    \\        if (sub == 0u) op_mul.run(left, right, cT1);
    \\        else op_acc.run(left, right, cT1);
    \\      }
    \\      const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb];
    \\      if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f), 0)) {
    \\        acc0 = nax_i8_deq(cT0[0u + 0u], s0, acc0);
    \\        acc1 = nax_i8_deq(cT0[0u + 1u], s0, acc1);
    \\        acc2 = nax_i8_deq(cT0[0u + 2u], s0, acc2);
    \\        acc3 = nax_i8_deq(cT0[0u + 3u], s0, acc3);
    \\        acc4 = nax_i8_deq(cT0[4u + 0u], s1, acc4);
    \\        acc5 = nax_i8_deq(cT0[4u + 1u], s1, acc5);
    \\        acc6 = nax_i8_deq(cT0[4u + 2u], s1, acc6);
    \\        acc7 = nax_i8_deq(cT0[4u + 3u], s1, acc7);
    \\        acc8 = nax_i8_deq(cT0[8u + 0u], s0, acc8);
    \\        acc9 = nax_i8_deq(cT0[8u + 1u], s0, acc9);
    \\        acc10 = nax_i8_deq(cT0[8u + 2u], s0, acc10);
    \\        acc11 = nax_i8_deq(cT0[8u + 3u], s0, acc11);
    \\        acc12 = nax_i8_deq(cT0[12u + 0u], s1, acc12);
    \\        acc13 = nax_i8_deq(cT0[12u + 1u], s1, acc13);
    \\        acc14 = nax_i8_deq(cT0[12u + 2u], s1, acc14);
    \\        acc15 = nax_i8_deq(cT0[12u + 3u], s1, acc15);
    \\        acc16 = nax_i8_deq(cT1[0u + 0u], s0, acc16);
    \\        acc17 = nax_i8_deq(cT1[0u + 1u], s0, acc17);
    \\        acc18 = nax_i8_deq(cT1[0u + 2u], s0, acc18);
    \\        acc19 = nax_i8_deq(cT1[0u + 3u], s0, acc19);
    \\        acc20 = nax_i8_deq(cT1[4u + 0u], s1, acc20);
    \\        acc21 = nax_i8_deq(cT1[4u + 1u], s1, acc21);
    \\        acc22 = nax_i8_deq(cT1[4u + 2u], s1, acc22);
    \\        acc23 = nax_i8_deq(cT1[4u + 3u], s1, acc23);
    \\        acc24 = nax_i8_deq(cT1[8u + 0u], s0, acc24);
    \\        acc25 = nax_i8_deq(cT1[8u + 1u], s0, acc25);
    \\        acc26 = nax_i8_deq(cT1[8u + 2u], s0, acc26);
    \\        acc27 = nax_i8_deq(cT1[8u + 3u], s0, acc27);
    \\        acc28 = nax_i8_deq(cT1[12u + 0u], s1, acc28);
    \\        acc29 = nax_i8_deq(cT1[12u + 1u], s1, acc29);
    \\        acc30 = nax_i8_deq(cT1[12u + 2u], s1, acc30);
    \\        acc31 = nax_i8_deq(cT1[12u + 3u], s1, acc31);
    \\      } else {
    \\        acc0 = fma(float(cT0[0u + 0u]), s0, acc0);
    \\        acc1 = fma(float(cT0[0u + 1u]), s0, acc1);
    \\        acc2 = fma(float(cT0[0u + 2u]), s0, acc2);
    \\        acc3 = fma(float(cT0[0u + 3u]), s0, acc3);
    \\        acc4 = fma(float(cT0[4u + 0u]), s1, acc4);
    \\        acc5 = fma(float(cT0[4u + 1u]), s1, acc5);
    \\        acc6 = fma(float(cT0[4u + 2u]), s1, acc6);
    \\        acc7 = fma(float(cT0[4u + 3u]), s1, acc7);
    \\        acc8 = fma(float(cT0[8u + 0u]), s0, acc8);
    \\        acc9 = fma(float(cT0[8u + 1u]), s0, acc9);
    \\        acc10 = fma(float(cT0[8u + 2u]), s0, acc10);
    \\        acc11 = fma(float(cT0[8u + 3u]), s0, acc11);
    \\        acc12 = fma(float(cT0[12u + 0u]), s1, acc12);
    \\        acc13 = fma(float(cT0[12u + 1u]), s1, acc13);
    \\        acc14 = fma(float(cT0[12u + 2u]), s1, acc14);
    \\        acc15 = fma(float(cT0[12u + 3u]), s1, acc15);
    \\        acc16 = fma(float(cT1[0u + 0u]), s0, acc16);
    \\        acc17 = fma(float(cT1[0u + 1u]), s0, acc17);
    \\        acc18 = fma(float(cT1[0u + 2u]), s0, acc18);
    \\        acc19 = fma(float(cT1[0u + 3u]), s0, acc19);
    \\        acc20 = fma(float(cT1[4u + 0u]), s1, acc20);
    \\        acc21 = fma(float(cT1[4u + 1u]), s1, acc21);
    \\        acc22 = fma(float(cT1[4u + 2u]), s1, acc22);
    \\        acc23 = fma(float(cT1[4u + 3u]), s1, acc23);
    \\        acc24 = fma(float(cT1[8u + 0u]), s0, acc24);
    \\        acc25 = fma(float(cT1[8u + 1u]), s0, acc25);
    \\        acc26 = fma(float(cT1[8u + 2u]), s0, acc26);
    \\        acc27 = fma(float(cT1[8u + 3u]), s0, acc27);
    \\        acc28 = fma(float(cT1[12u + 0u]), s1, acc28);
    \\        acc29 = fma(float(cT1[12u + 1u]), s1, acc29);
    \\        acc30 = fma(float(cT1[12u + 2u]), s1, acc30);
    \\        acc31 = fma(float(cT1[12u + 3u]), s1, acc31);
    \\      }
    \\    }
    \\    if (kb + 1u < KB) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (active) {
    \\    const size_t o0 = (size_t)(row0 + uint(origin.y)) * (size_t)(ODIM);
    \\    const size_t o1 = o0 + 8u * (size_t)(ODIM);
    \\    const uint sg_nlive = nlive - sg_row;
    \\    // moe_i8_bn64.serves and the grid guarantee a full 64-column tile.
    \\    const uint col = output_base + uint(origin.x);
    \\    if (uint(origin.y) < sg_nlive) {
    \\      *(device half4 *)(y + o0 + col + 0u) = half4(half(acc0 * sw_f32), half(acc1 * sw_f32), half(acc2 * sw_f32), half(acc3 * sw_f32));
    \\      *(device half4 *)(y + o0 + col + 16u) = half4(half(acc8 * sw_f32), half(acc9 * sw_f32), half(acc10 * sw_f32), half(acc11 * sw_f32));
    \\      *(device half4 *)(y + o0 + col + 32u) = half4(half(acc16 * sw_f32), half(acc17 * sw_f32), half(acc18 * sw_f32), half(acc19 * sw_f32));
    \\      *(device half4 *)(y + o0 + col + 48u) = half4(half(acc24 * sw_f32), half(acc25 * sw_f32), half(acc26 * sw_f32), half(acc27 * sw_f32));
    \\    }
    \\    if (uint(origin.y) + 8u < sg_nlive) {
    \\      *(device half4 *)(y + o1 + col + 0u) = half4(half(acc4 * sw_f32), half(acc5 * sw_f32), half(acc6 * sw_f32), half(acc7 * sw_f32));
    \\      *(device half4 *)(y + o1 + col + 16u) = half4(half(acc12 * sw_f32), half(acc13 * sw_f32), half(acc14 * sw_f32), half(acc15 * sw_f32));
    \\      *(device half4 *)(y + o1 + col + 32u) = half4(half(acc20 * sw_f32), half(acc21 * sw_f32), half(acc22 * sw_f32), half(acc23 * sw_f32));
    \\      *(device half4 *)(y + o1 + col + 48u) = half4(half(acc28 * sw_f32), half(acc29 * sw_f32), half(acc30 * sw_f32), half(acc31 * sw_f32));
    \\    }
    \\  }
    \\  // The next run fills buffer 0. Only odd KB ends with readers still using it.
    \\  if (((KB & 1u) != 0u && run_end < end) || ((KB & 1u) != 0u && win + stride < limit)) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  row = run_end;
    \\}
    \\}
;

test "mixedSourceNsg, mixedGroupedSourceNsg, retile, and residentBody preserve all anchors" {
    const t = std.testing;
    const alloc = t.allocator;
    const classes = [_]RateClass{
        .{ .gate = 32, .up = 40 },
        .{ .gate = 44, .up = 48 },
        .{ .gate = 64, .up = 32 },
    };
    const down_classes = [_]RateClass{
        .{ .gate = 32 },
        .{ .gate = 44 },
        .{ .gate = 64 },
    };
    for ([_]bool{ false, true }) |tm| {
        for ([_]Kind{ .pair, .down, .pair_prepared, .down_prepared, .pair_split }) |kind| {
            const cls = if (kind.isDown()) &down_classes else &classes;
            const nsg_modes: []const bool = if (kind == .pair_prepared or kind == .down_prepared) &.{ false, true } else &.{false};
            for (nsg_modes) |nsg| {
                const limit: c_int = if (kind == .down) 7 else 0;
                const src = try mixedSourceNsg(alloc, kind, cls, limit, tm, nsg);
                defer alloc.free(src);
                if (kind == .pair_prepared or kind == .down_prepared) try t.expect(std.mem.indexOf(u8, src, "trellis_use_p1_4grp") != null);
                if (nsg) try t.expect(std.mem.indexOf(u8, src, "uint(NSG)") != null);
                const res = try residentBody(alloc, src, .mixed(kind, 0, !tm, tm));
                defer alloc.free(res);
                const fold = try foldResidentBody(alloc, src, .mixed(kind, 0, !tm, tm));
                defer alloc.free(fold);
                try t.expect(res.len > 0 and fold.len > 0);
            }
        }
        for ([_]Kind{ .pair_prepared, .down_prepared }) |kind| {
            const cls = if (kind.isDown()) &down_classes else &classes;
            for ([_]c_int{ 2, 4 }) |grp| {
                for ([_]bool{ false, true }) |nsg| {
                    const gx = try mixedGroupedSourceNsg(alloc, kind, cls, grp, tm, true, false, nsg);
                    defer alloc.free(gx);
                    try t.expect(std.mem.indexOf(u8, gx, "trellis_use_p1_4grp") != null);
                    if (nsg) try t.expect(std.mem.indexOf(u8, gx, "uint(NSG)") != null);
                    const res = try residentBody(alloc, gx, .mixed(kind, grp, !tm, tm));
                    defer alloc.free(res);
                    const fold = try foldResidentBody(alloc, gx, .mixed(kind, grp, !tm, tm));
                    defer alloc.free(fold);
                    try t.expect(res.len > 0 and fold.len > 0);
                }
            }
        }
    }
    // Verify `residentBody` and `foldResidentBody` pair_rules index guards (`pack_pair` + `shared_nax_pair`).
    const snax_both = "(size_t)OT + ot; (size_t)OT * PACKED_W; (size_t)tk0 * OT + ot0; (tk - tk0) * OT * PACKED_W;";
    const res_snax = try residentBody(alloc, snax_both, .{ .pack_pair = true, .shared_nax_pair = true });
    defer alloc.free(res_snax);
    try t.expect(std.mem.indexOf(u8, res_snax, "OT_STRIDE + OT_LO + ot0") != null);
    try t.expect(std.mem.indexOf(u8, res_snax, "- tk0) * OT_STRIDE * PACKED_W") != null);
    const fold_snax = try foldResidentBody(alloc, snax_both, .{ .pack_pair = true, .shared_nax_pair = true });
    defer alloc.free(fold_snax);
    try t.expect(std.mem.indexOf(u8, fold_snax, "+ uint(OT_LO) + ot0") != null);
    try t.expect(std.mem.indexOf(u8, fold_snax, "- tk0) * (OT_STRIDE != 0 ? uint(OT_STRIDE) : OT) * PACKED_W") != null);
    const missing_stride = "(size_t)OT + ot; (size_t)tk0 * OT + ot0; (tk - tk0) * OT * PACKED_W;";
    if (residentBody(alloc, missing_stride, .{ .pack_pair = true })) |b| {
        alloc.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
    if (foldResidentBody(alloc, missing_stride, .{ .pack_pair = true })) |b| {
        alloc.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
    const missing_snax = "(size_t)OT + ot; (size_t)OT * PACKED_W; (tk - tk0) * OT * PACKED_W;";
    if (residentBody(alloc, missing_snax, .{ .shared_nax_pair = true })) |b| {
        alloc.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
    if (foldResidentBody(alloc, missing_snax, .{ .shared_nax_pair = true })) |b| {
        alloc.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
}

test "clampSwiglu frees its working buffer on anchor error and OOM without leaking" {
    const t = std.testing;
    if (clampSwiglu(t.allocator, "no anchors here", 7)) |b| {
        t.allocator.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
    if (clampSwiglu(t.allocator, "no anchors here", -7)) |b| {
        t.allocator.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);

    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 1 });
    if (clampSwiglu(failing.allocator(), src_fused.DOWN_FUSED_SOURCE, 7)) |b| {
        failing.allocator().free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.OutOfMemory, err);
}

test "mixedSourceNsg and mixedGroupedSourceNsg reject more than max_groups * 2 distinct rates without OOB" {
    const t = std.testing;
    var too_many: [max_groups + 1]RateClass = undefined;
    for (&too_many, 0..) |*c, i| {
        c.* = .{ .gate = @intCast(16 + i * 4), .up = @intCast(18 + i * 4) };
    }
    if (mixedSourceNsg(t.allocator, .pair_prepared, &too_many, 0, false, false)) |b| {
        t.allocator.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
    if (mixedGroupedSourceNsg(t.allocator, .pair_prepared, &too_many, 2, false, false, false, false)) |b| {
        t.allocator.free(b);
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqual(error.RateGroupSourceAnchor, err);
}

test "SELECT_G2, contiguous pair-partial layout, and prefill optimizations apply cleanly and are idempotent" {
    const a = std.testing.allocator;
    const classes = [_]RateClass{.{ .gate = 32, .up = 40 }};
    const down_classes = [_]RateClass{.{ .gate = 32 }};

    // JIT path: pair_prepared g2 lowreg gets SELECT_G2 + PLANE float4 partials, no trailing barrier.
    const lr = try mixedGroupedSource(a, .pair_prepared, &classes, 2, true, false, true);
    defer a.free(lr);
    try std.testing.expect(std.mem.indexOf(u8, lr, "const uint first_w = first >> 5u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, lr, "constexpr uint PLANE = 16u * OTPT_CAP * uint(GROUP);") != null);
    try std.testing.expect(std.mem.indexOf(u8, lr, "sum += p4[g * (PLANE / 4u)];") != null);
    try std.testing.expect(std.mem.indexOf(u8, lr, "*(device float4 *)") != null);
    try std.testing.expect(std.mem.indexOf(u8, lr, "partial[((j * uint(OTPT) + o) * SGS") == null);
    try std.testing.expect(std.mem.indexOf(u8, lr, OLD_G2_SELECT_LR) == null);

    // Metallib path (foldResidentBody) on g2 pair_prepared (2x PAIR1 + unified epilogue) rewrites SELECT_G2 and is idempotent.
    const p_raw = try src_fused.pairPreparedGroupedSourceAlloc(a, 2);
    defer a.free(p_raw);
    const p_proj = try replaceOnce(a, p_raw, "const uint split = uint(threadgroup_position_in_grid.z);", "const uint proj = uint(threadgroup_position_in_grid.z) & 1u;\nconst uint split = uint(threadgroup_position_in_grid.z) >> 1u;");
    defer a.free(p_proj);
    const p_loop = try replaceEvery(a, p_proj, PAIR_LOOP, "{\n");
    defer a.free(p_loop);
    const p_stripped = try stripG2PerArmEpilogue(a, p_loop, true);
    defer a.free(p_stripped);
    const p_uni = try std.mem.concat(a, u8, &.{ p_stripped, g2UnifiedEpilogue(true, false) });
    defer a.free(p_uni);
    const p_folded = try foldResidentBody(a, p_uni, .mixed(.pair_prepared, 2, false, true));
    defer a.free(p_folded);
    try std.testing.expect(std.mem.indexOf(u8, p_folded, "const uint first_w = first >> 5u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, p_folded, OLD_G2_SELECT_REG) == null);
    try std.testing.expect(std.mem.indexOf(u8, p_folded, "*(device float4 *)") != null);
    const p_folded2 = try foldResidentBody(a, p_folded, .mixed(.pair_prepared, 2, false, true));
    defer a.free(p_folded2);
    try std.testing.expectEqualStrings(p_folded, p_folded2);

    // JIT + metallib path: pair_prepared g2 (non-lr) gets SELECT_G2 and part_s/part_l TG shrink.
    const g2 = try mixedGroupedSource(a, .pair_prepared, &classes, 2, true, true, false);
    defer a.free(g2);
    try std.testing.expect(std.mem.indexOf(u8, g2, "const uint first_w = first >> 5u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, g2, OLD_G2_SELECT_REG) == null);
    const g2_nsg = try mixedGroupedSourceNsg(a, .pair_prepared, &classes, 2, true, true, false, true);
    defer a.free(g2_nsg);
    const g2_folded = try foldResidentBody(a, g2_nsg, .mixed(.pair_prepared, 2, false, true));
    defer a.free(g2_folded);
    try std.testing.expect(std.mem.indexOf(u8, g2_folded, "part_s[4u * PLANE]") != null);

    // JIT + metallib path: down_prepared g0/g2 gets SELECT_G2 (g2), aligned float4 partial loads,
    // half4 stores with no trailing barrier, and part_s/part_l TG shrink.
    const dg0 = try mixedSourceNsg(a, .down_prepared, &down_classes, 0, true, true);
    defer a.free(dg0);
    try std.testing.expect(std.mem.indexOf(u8, dg0, NEW_SG_SUM_VEC4) != null);
    try std.testing.expect(std.mem.indexOf(u8, dg0, OLD_SG_SUM_SCALAR) == null);
    try std.testing.expect(std.mem.indexOf(u8, dg0, DOWN_HALF4_TRAILING_BARRIER) == null);
    const dg0_folded = try foldResidentBody(a, dg0, .mixed(.down_prepared, 0, false, true));
    defer a.free(dg0_folded);
    try std.testing.expect(std.mem.indexOf(u8, dg0_folded, "part_s[4u * 16u * OTPT_CAP]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dg0_folded, NEW_SG_SUM_VEC4) != null);

    const dg2 = try mixedGroupedSource(a, .down_prepared, &down_classes, 2, true, true, false);
    defer a.free(dg2);
    try std.testing.expect(std.mem.indexOf(u8, dg2, "const uint first_w = first >> 5u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dg2, OLD_G2_SELECT_REG) == null);
    try std.testing.expect(std.mem.indexOf(u8, dg2, NEW_SG_SUM_VEC4) != null);
    try std.testing.expect(std.mem.indexOf(u8, dg2, OLD_SG_SUM_SCALAR) == null);
    const dg2_nsg = try mixedGroupedSourceNsg(a, .down_prepared, &down_classes, 2, true, true, false, true);
    defer a.free(dg2_nsg);
    const dg2_folded = try foldResidentBody(a, dg2_nsg, .mixed(.down_prepared, 2, false, true));
    defer a.free(dg2_folded);
    try std.testing.expect(std.mem.indexOf(u8, dg2_folded, "part_s[4u * PLANE]") != null);
    try std.testing.expect(std.mem.indexOf(u8, dg2_folded, NEW_SG_SUM_VEC4) != null);
    const dg2_folded2 = try foldResidentBody(a, dg2_folded, .mixed(.down_prepared, 2, true, false));
    defer a.free(dg2_folded2);
    try std.testing.expectEqualStrings(dg2_folded, dg2_folded2);

    // g4 must stay untouched by G2 selection rewrite.
    const g4 = try mixedGroupedSource(a, .pair_prepared, &classes, 4, true, true, false);
    defer a.free(g4);
    try std.testing.expect(std.mem.indexOf(u8, g4, "const uint first_w = first >> 5u;") == null);

    // Prefill bit-exact optimizations present (keep `simd_sum` anchor for `metallib_trellis_moe.foldPrepI8Max`).
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "const bool fin = (simd_sum(uint(!metal::isfinite(ga))) == 0u);") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "m * 0x1.0p64f") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "threadgroup uint2 tg_meta[4][32];") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "threadgroup uint2 tg_meta[2][32];") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "*(const device uint4 *)") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "*(device uint4 *)(yg + yb)") != null);
    try std.testing.expect(std.mem.indexOf(u8, SHARED_PREFILL_PREP_I8_SOURCE, "*(const device uint4 *)") != null);
    try std.testing.expect(std.mem.indexOf(u8, SHARED_PREFILL_PREP_I8_SOURCE, "*(device uint4 *)(yg + yb)") != null);
    try std.testing.expect(std.mem.indexOf(u8, SHARED_PREFILL_PREP_I8_SOURCE, "for (uint r = 0u; r < 8u; r++)") == null);
    // Zero-shuffle 512-element TG-SRAM arm uses no simd_shuffle_xor in either routed or shared fast path.
    const fast512_end_a = std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE, "} else if ((uint(IDIM) & 255u) == 0u") orelse return error.MissingAnchor;
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_PAIR_PREP_I8_SOURCE[0..fast512_end_a], "simd_shuffle") == null);
    const fast512_end_b = std.mem.indexOf(u8, SHARED_PREFILL_PREP_I8_SOURCE, "} else {\n  const uint slot = uint(threadgroup_position_in_grid.y) * 4u + sg;") orelse return error.MissingAnchor;
    try std.testing.expect(std.mem.indexOf(u8, SHARED_PREFILL_PREP_I8_SOURCE[0..fast512_end_b], "simd_shuffle") == null);
    const wrapped = try wrapFzPrefillPrepI8Tg(a, "body");
    defer a.free(wrapped);
    try std.testing.expect(std.mem.indexOf(u8, wrapped, "threadgroup float2 fz_tg_h[2][256];") != null);
    try std.testing.expect(std.mem.indexOf(u8, wrapped, "threadgroup uint fz_tg_max[2][4][8];") != null);
    try std.testing.expect(std.mem.indexOf(u8, wrapped, "threadgroup uint4 fz_tg_i8[2][32];") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_REDUCE_PLANES_SOURCE, "threadgroup uint4 tg_meta[4][32];") != null);
    try std.testing.expect(std.mem.indexOf(u8, PREFILL_REDUCE_PLANES_SOURCE, "*(device uint4 *)") != null);
    try std.testing.expect(std.mem.indexOf(u8, MID_PLANES_MULTI_SOURCE, "half4 shg = half4(0.0h), shu = half4(0.0h), shd = half4(0.0h);") != null);
    try std.testing.expect(std.mem.indexOf(u8, MID_PLANES_MULTI_I8_SOURCE, "half4 shg = half4(0.0h), shu = half4(0.0h), shd = half4(0.0h);") != null);
    try std.testing.expect(std.mem.indexOf(u8, MID_PLANES_MULTI_I8_SOURCE, "const bool fin = (simd_sum(uint(!metal::isfinite(ga))) == 0u);") != null);
}

test "stripG2PerArmEpilogue and g2UnifiedEpilogue hoist g2 pair/down epilogues cleanly" {
    const a = std.testing.allocator;
    const p_raw = try src_fused.pairPreparedGroupedSourceAlloc(a, 2);
    defer a.free(p_raw);
    const p_stripped = try stripG2PerArmEpilogue(a, p_raw, true);
    defer a.free(p_stripped);
    try std.testing.expect(std.mem.indexOf(u8, p_stripped, "threadgroup_barrier(mem_flags::mem_threadgroup);") == null);
    try std.testing.expect(std.mem.indexOf(u8, p_stripped, "device float *y = (proj == 0u) ? yg : yu;") == null);
    try std.testing.expect(std.mem.indexOf(u8, p_stripped, "if (tk + 2u * SGS < tk1)") == null);
    try std.testing.expect(std.mem.indexOf(u8, g2UnifiedEpilogue(true, false), "for (uint g = 0u; g < 4u; g++) sum += *(const threadgroup float4 *)(p + g * PLANE);") != null);
    try std.testing.expect(std.mem.indexOf(u8, g2UnifiedEpilogue(true, true), "if (SGS == 16u)") != null);

    const d_raw = try src_fused.downGroupedSourceAlloc(a, 2);
    defer a.free(d_raw);
    const d_stripped = try stripG2PerArmEpilogue(a, d_raw, false);
    defer a.free(d_stripped);
    try std.testing.expect(std.mem.indexOf(u8, d_stripped, "threadgroup_barrier(mem_flags::mem_threadgroup);") == null);
    try std.testing.expect(std.mem.indexOf(u8, d_stripped, "if (tk + 2u * SGS < IT)") == null);
    try std.testing.expect(std.mem.indexOf(u8, g2UnifiedEpilogue(false, true), "*(device half4 *)") != null);
}
