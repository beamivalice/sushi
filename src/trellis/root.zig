//! EXL3 trellis experts: routed MoE banks in turboderp's EXL3 format, decoded
//! and multiplied by Metal kernels. A module, so each of Sushi's roots (`sushi`,
//! `bento`, the engine dylib, `gen-metallib`) serves the same code through an
//! `tensor_host` import whose root exposes `pub const tensor`, `log` and `io_util`.
const std = @import("std");
const tensor_host = @import("tensor_host");
pub const unit_split = if (@hasDecl(tensor_host, "unit_split")) tensor_host.unit_split else struct {
    pub const units_enabled: bool = false;
};
const types = @import("types.zig");
const mlx = tensor_host.tensor;
const host_side = @import("host_side.zig");
const sources = @import("sushi_trellis_sources");
const expectError = sources.test_expect.expectError;

comptime {
    if (@hasDecl(tensor_host, "unit_split") and tensor_host.unit_split.call_trellis_extern) {
        @compileError("remote -Dunits=true callers must wire sushi_trellis to src/trellis/client.zig");
    }
}

pub const device = sources.device;
pub const policy = sources.policy;
pub const format = sources.format;
pub const pack = @import("pack.zig");
pub const kernels = @import("expert_trellis_kernels.zig");
pub const moe_i8_bn128 = @import("moe_i8_bn128.zig");
pub const moe_i8_bm32 = @import("moe_i8_bm32.zig");
pub const moe_i8_bn64 = @import("moe_i8_bn64.zig");
pub const kernels_source_f16 = sources.kernels_source_f16;
pub const kernels_source_i8 = sources.kernels_source_i8;
pub const kernels_source_fused = sources.kernels_source_fused;
pub const kernel_source = @import("kernel_source.zig");
pub const sorted_windows = @import("sorted_windows.zig");
pub const fuse = @import("fuse.zig");
pub const project_rows = @import("project_rows.zig");
pub const coop_rows2 = @import("coop_rows2.zig");
pub const fold_clamped = @import("fold_clamped.zig");
pub const riders_gated = @import("riders_gated.zig");
pub const shared_trellis = @import("shared_trellis.zig");
pub const fold_gated = @import("fold_gated.zig");
pub const prefill_grid = @import("prefill_grid.zig");
pub const codebook_tables = sources.codebook_tables;
/// Test-only: the f32-truth helpers the geometry and real-pack parity tests share.
pub const f32_truth = @import("f32_truth.zig");
/// Test and bench only: synthetic random banks.
pub const synth = @import("synth.zig");

/// One projection's bank, expert e on axis 0: `trellis` U16 [E, in/16, out/16, n],
/// `suh` F16 [E, in], `svh` F16 [E, out].
pub const Proj = types.Proj;
pub const group_layout = @import("layout.zig");
pub const GroupLayout = group_layout.Layout;
pub const rate_groups = @import("rate_groups.zig");
pub const rate_groups_kernels = sources.rate_groups_kernels;
pub const Ragged = rate_groups.Ragged;
pub const linear = @import("linear.zig");
pub const trunk_gemm = @import("trunk_gemm.zig");
pub const trunk = @import("trunk.zig");
pub const stq_bank = @import("stq_bank.zig");
pub const stq_embed = @import("stq_embed.zig");
pub const side_cache = @import("side_cache.zig");
pub const Bank = types.Bank;

/// Frees the arrays cached for side `side` of the host (`host_side.of`): the GEMM inputs and every `side_cache`, the
/// host's own included. For a side no model uses any more; the next model's first asks make them again.
pub fn dropHostArrays(side: u1) void {
    linear.dropGemmInputs(side);
    side_cache.dropAll(side);
}

/// Routed SwiGLU experts over `x` [B, S, D] for the top-k `inds`/`scores` [B, S, K],
/// returned in x's shape and dtype. Decode through 16 rows. Wider verify rows
/// keep decode unless Cooler can run sorted NAX. Ordinary wider inputs use prefill.
pub fn moe(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool) anyerror!mlx.mlx_array {
    return moeOutput(s, x, bank, inds, scores, dec, verify_rows, mlx.mlx_array_dtype(x), null, null);
}

fn sharedMatchesRows(shared: mlx.mlx_array, xsh: []const c_int, rows: c_int, d: c_int) bool {
    const vsh = mlx.getShape(shared);
    if (std.mem.eql(c_int, vsh, xsh)) return true;
    return vsh.len == 2 and vsh[0] == rows and vsh[1] == d;
}

fn sharedGateMatchesRows(gate: mlx.mlx_array, xsh: []const c_int, rows: c_int) bool {
    if (mlx.mlx_array_size(gate) != @as(usize, @intCast(rows))) return false;
    const gsh = mlx.getShape(gate);
    if (rows == 1 and gsh.len == 0) return true;
    if (gsh.len == 1 and gsh[0] == rows) return true;
    if (gsh.len == 2 and gsh[0] == rows and gsh[1] == 1) return true;
    return gsh.len == xsh.len and std.mem.eql(c_int, gsh[0 .. xsh.len - 1], xsh[0 .. xsh.len - 1]) and gsh[gsh.len - 1] == 1;
}

/// Add an already gated shared expert, preserving the routed output's rounding.
pub fn moeWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, shared: mlx.mlx_array) anyerror!mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const d = xsh[xsh.len - 1];
    const rows = xsh[0] * xsh[1];
    if (rows >= 1 and rows <= kernels.DECODE_ROWS_MAX and mlx.mlx_array_dtype(shared) == mlx.mlx_array_dtype(x) and
        sharedMatchesRows(shared, xsh, rows, d) and mlx.getShape(bank.gate.trellis)[3] == mlx.getShape(bank.up.trellis)[3])
    {
        return moeOutput(s, x, bank, inds, scores, dec, verify_rows, mlx.mlx_array_dtype(x), shared, null);
    }
    const routed = try moe(s, x, bank, inds, scores, dec, verify_rows);
    defer _ = mlx.mlx_array_free(routed);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, routed, shared, s));
    return out;
}

/// Decode rows (`1..DECODE_ROWS_MAX`) add `sigmoid(gate) * down` (the shared expert, bf16) in the finish reduce,
/// bit-identical to the Sigmoid, Multiply and Add ops it replaces; any other shape (including scalar-broadcast gate on
/// multi-row inputs) or dtype runs those ops.
pub fn moeWithGatedShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, down: mlx.mlx_array, gate: mlx.mlx_array) anyerror!mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const d = xsh[xsh.len - 1];
    const rows = xsh[0] * xsh[1];
    if (rows >= 1 and rows <= kernels.DECODE_ROWS_MAX and mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(down) == .bfloat16 and
        mlx.mlx_array_dtype(gate) == .bfloat16 and sharedMatchesRows(down, xsh, rows, d) and sharedGateMatchesRows(gate, xsh, rows) and
        mlx.getShape(bank.gate.trellis)[3] == mlx.getShape(bank.up.trellis)[3])
    {
        return moeOutput(s, x, bank, inds, scores, dec, verify_rows, .bfloat16, down, gate);
    }
    const routed = try moe(s, x, bank, inds, scores, dec, verify_rows);
    defer _ = mlx.mlx_array_free(routed);
    if (try mlx.engine.fusedChain(mlx.engine.chains.sigmoid_gated_add, s, &.{ routed, gate, down })) |out| return out;
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_multiply(&gated, sig, down, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, routed, gated, s));
    return out;
}

fn moeOutput(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, shared_gate: ?mlx.mlx_array) !mlx.mlx_array {
    return moeOutputClamped(s, x, bank, inds, scores, dec, verify_rows, out_dtype, shared, shared_gate, 0);
}

/// SwiGLU clamp placement: pre-SiLU (`silu(min(g, L)) * clamp(u, -L, L)`) or post-SiLU
/// (`min(silu(g), L) * clamp(u, -L, L)`).
pub const ClampMode = types.ClampMode;

/// Encodes `(mode, limit)` as the signed `CLAMP_LIMIT` kernel argument: `> 0` pre-SiLU,
/// `< 0` post-SiLU (magnitude `-limit`), `0` unclamped.
pub const signedClampLimit = types.signedClampLimit;

/// Gate is upper-clamped before SiLU and up is symmetrically clamped (`silu(min(g, limit)) * clamp(u, -limit, limit)`).
/// Packed expert rates remain 2–4 bpw.
pub fn moeClamped(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int) anyerror!mlx.mlx_array {
    return moeClampedWithShared(s, x, bank, inds, scores, dec, limit, null);
}

/// A decode row may fold an already computed shared expert (same dtype and size as the output) into the finish reduce.
pub fn moeClampedWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int, shared: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    const signed = try signedClampLimit(.pre_silu, limit);
    return moeClampedValidated(s, x, bank, inds, scores, dec, signed, shared);
}

/// Gate is upper-clamped AFTER SiLU and up is symmetrically clamped (`min(silu(g), limit) * clamp(u, -limit, limit)`).
pub fn moePostSiluClamped(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int) anyerror!mlx.mlx_array {
    return moePostSiluClampedWithShared(s, x, bank, inds, scores, dec, limit, null);
}

/// `moePostSiluClamped` with an optional pre-computed shared expert folded into a decode row's finish reduce.
pub fn moePostSiluClampedWithShared(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, limit: c_int, shared: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    const signed = try signedClampLimit(.post_silu, limit);
    return moeClampedValidated(s, x, bank, inds, scores, dec, signed, shared);
}

fn moeClampedValidated(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, signed_limit: c_int, shared: ?mlx.mlx_array) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const ix = mlx.getShape(inds);
    if (sh.len != 3 or ix.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[0] != ix[0] or sh[1] != ix[1] or ix[2] <= 0 or ix[2] > kernels.REDUCE_MAX_TOPK) return error.BadTrellisShape;
    if (sh[2] <= 0 or @mod(sh[2], 128) != 0 or !std.mem.eql(c_int, ix, mlx.getShape(scores))) return error.BadTrellisShape;
    const xd = mlx.mlx_array_dtype(x);
    const id = mlx.mlx_array_dtype(inds);
    const sd = mlx.mlx_array_dtype(scores);
    if ((xd != .bfloat16 and xd != .float32 and xd != .float16) or
        (id != .uint32 and id != .int32) or
        (sd != .float32 and sd != .bfloat16 and sd != .float16)) return error.BadTrellisDtype;
    const rows = std.math.mul(c_int, sh[0], sh[1]) catch return error.BadTrellisShape;
    _ = std.math.mul(c_int, rows, ix[2]) catch return error.BadTrellisShape;
    const gs = mlx.getShape(bank.gate.trellis);
    if (gs.len != 4 or gs[0] <= 0 or gs[2] <= 0 or gs[2] > std.math.maxInt(c_int) / 16) return error.BadTrellisShape;
    const width = gs[2] * 16;
    try validateClampedProjection(bank.gate, gs[0], sh[2], width);
    try validateClampedProjection(bank.up, gs[0], sh[2], width);
    try validateClampedProjection(bank.down, gs[0], width, sh[2]);
    return moeOutputClamped(s, x, bank, inds, scores, dec, false, mlx.mlx_array_dtype(x), shared, null, signed_limit);
}

pub const validateClampedProjection = types.validateClampedProjection;

// The root entry points promise serial decode order through 16 rows and on legacy MLX.
fn wideVerifyOn(s: mlx.mlx_stream, rows: c_int) bool {
    return rows > kernels.DECODE_ROWS_MAX and rows <= policy.NAX_ROWS_MAX and
        host_side.of(s) == 1 and !rate_groups.routed_nax_off and !kernels.routedNaxOff();
}

fn moeOutputClamped(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, shared_gate: ?mlx.mlx_array, limit: c_int) !mlx.mlx_array {
    try dec.requireTable();
    // Which kernel a dispatch picks is read off ONE process-global codebook,
    // and several EXL3 packs can be resident at once: set it per call.
    kernels.setDecodeParams(dec);
    const xsh = mlx.getShape(x);
    const xd = out_dtype;
    const B = xsh[0];
    const S = xsh[1];
    const D = xsh[xsh.len - 1];
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ B * S, D }, 2, s));
    const ish = mlx.getShape(inds);
    const K = ish[ish.len - 1];
    var slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots);
    try mlx.check(mlx.mlx_reshape(&slots, inds, &[_]c_int{B * S * K}, 1, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_reshape(&sc, scores, &[_]c_int{B * S * K}, 1, s));
    var slots_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots_u);
    try mlx.check(mlx.mlx_astype(&slots_u, slots, .uint32, s));
    const rows: usize = @intCast(B * S);
    if (rows >= 2) {
        kernels.dumpUnionHist(slots_u, rows, @intCast(K)) catch {};
    }
    const g = bank.gate;
    const u = bank.up;
    const d = bank.down;
    const sorted_verify = verify_rows and limit == 0 and shared == null and shared_gate == null and
        wideVerifyOn(s, B * S) and kernels.uniformVerifyNax(g.trellis, B * S, K);
    const y = if (limit != 0)
        try kernels.moeSwigluClampedWithShared(s, x2, g.trellis, g.suh, g.svh, u.trellis, u.suh, u.svh, d.trellis, d.suh, d.svh, slots_u, sc, K, limit, xd, shared)
    else if (rows <= kernels.DECODE_ROWS_MAX or (verify_rows and !sorted_verify))
        if (mlx.getShape(g.trellis)[3] == mlx.getShape(u.trellis)[3])
            try kernels.moeSwigluFusedWithShared(s, x2, g.trellis, g.suh, g.svh, u.trellis, u.suh, u.svh, d.trellis, d.suh, d.svh, slots_u, sc, xd, shared, shared_gate)
        else
            try moeMixedDecode(s, x2, bank, slots_u, sc, K, xd)
    else
        try kernels.moePrefillWith(s, x2, g.trellis, g.suh, g.svh, u.trellis, u.suh, u.svh, d.trellis, d.suh, d.svh, slots_u, sc, K, null, sorted_verify);
    defer _ = mlx.mlx_array_free(y);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, xsh.ptr, @intCast(xsh.len), s));
    if (mlx.mlx_array_dtype(out) != xd) {
        var cast = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, out, xd, s));
        _ = mlx.mlx_array_free(out);
        return cast;
    }
    return out;
}

pub const Spec = types.Spec;
const rateFromConfigK = types.rateFromConfigK;

pub const parseExpertQuant = types.parseExpertQuant;

/// One `expert_quant`-shaped block (`trunk_quant` too): format, k, codebook, window and the STQ table.
pub const parseQuantBlock = types.parseQuantBlock;

/// A shard that holds routed trellis tensors stamps the order they are stored in (`tile_order`), and nothing for the
/// pack order; any other stamp, or one that differs from `expert_quant.tile_order`, is `TrellisShardStampMismatch`.
pub const shardTileOrderAgrees = types.shardTileOrderAgrees;

pub const shardStampAgrees = types.shardStampAgrees;

fn specFromConfigJson(allocator: std.mem.Allocator, raw: []const u8) !Spec {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    return parseExpertQuant(parsed.value.object);
}

test "an EXL3 pack's codeword window is 16 unless its config names one this build decodes" {
    const t = std.testing;
    const base = "{\"expert_quant\":{\"format\":\"exl3\",\"k\":2.5,\"codebook\":\"mcg\"";
    try t.expectEqual(format.Window.w16, (try specFromConfigJson(t.allocator, base ++ "}}")).window);
    try t.expectEqual(format.Window.w16, (try specFromConfigJson(t.allocator, base ++ ",\"window\":16}}")).window);
    try t.expectEqual(format.Window.w12, (try specFromConfigJson(t.allocator, base ++ ",\"window\":12}}")).window);
    try t.expectEqual(format.Window.w11, (try specFromConfigJson(t.allocator, base ++ ",\"window\":11}}")).window);
    try t.expectEqual(format.Window.w10, (try specFromConfigJson(t.allocator, base ++ ",\"window\":10}}")).window);
    try t.expectEqual(format.Window.w8, (try specFromConfigJson(t.allocator, base ++ ",\"window\":8}}")).window);
    // The same bitstream decodes to different weights at each width, so an
    // unreadable one is a refusal, never a fallback to 16.
    try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, base ++ ",\"window\":17}}"));
    try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, base ++ ",\"window\":7}}"));
    try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, base ++ ",\"window\":\"12\"}}"));
}

test "an expert_quant tile_order names pair_major, absence is the pack order, any other value is refused by name" {
    const t = std.testing;
    const base = "{\"expert_quant\":{\"format\":\"exl3\",\"k\":2.5,\"codebook\":\"mcg\"";
    try t.expectEqual(format.TileOrder.pack, (try specFromConfigJson(t.allocator, base ++ "}}")).tile_order);
    try t.expectEqual(format.TileOrder.pair_major, (try specFromConfigJson(t.allocator, base ++ ",\"tile_order\":\"pair_major\"}}")).tile_order);
    for ([_][]const u8{ "\"pack\"", "\"Pair_Major\"", "\"\"", "1", "null", "true" }) |bad| {
        var buf: [160]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{s},\"tile_order\":{s}}}}}", .{ base, bad });
        try expectError(error.TrellisTileOrderUnsupported, specFromConfigJson(t.allocator, raw));
    }
}

test "an EXL3 pack naming a codebook this build does not decode is refused" {
    const t = std.testing;
    try expectError(error.ExpertLayoutUnsupported, specFromConfigJson(t.allocator,
        \\{"expert_quant":{"format":"exl3","k":2.5,"codebook":"mul2","window":12}}
    ));
}

test "an EXL3 pack written before the alpha codebook's rename names it andonly" {
    const t = std.testing;
    const spec = try specFromConfigJson(t.allocator,
        \\{"expert_quant":{"format":"exl3","k":2,"codebook":"andonly","window":15}}
    );
    try t.expectEqual(format.Codebook.alpha, spec.codebook);
    try t.expectEqual(format.Window.w15, spec.window);
}

const SPEC1_TABLE = ",\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"";
const PAIR1_TABLE = ",\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"";
const STD1_TABLE = ",\"codebook_table\":\"std1\",\"codebook_digest\":\"c5dba171\"";

test "PAIR1 W18 v3 admits only stamped W18 at K2 through K5" {
    const t = std.testing;
    const v3 = comptime codebook_tables.lookup("pair1-w18-v3").?;
    try t.expectEqualStrings(v3.digest, &codebook_tables.digestOfTable(v3));
    const header = "{\"expert_quant\":{\"format\":\"stq\",\"codebook\":\"pair1\",\"codebook_table\":\"pair1-w18-v3\",\"codebook_digest\":\"";
    const json = header ++ v3.digest ++ "\",\"window\":18,\"k\":";
    const spec = try specFromConfigJson(t.allocator, json ++ "5}}");
    const dec = format.Decode{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
    try t.expect(dec.isPair1W18V3());
    try dec.requireTable();
    try dec.checkShardTable(v3.name, v3.digest);
    try expectError(error.TrellisShardStampMismatch, dec.checkShardTable(null, null));
    try expectError(error.TrellisShardStampMismatch, dec.checkShardTable(v3.name, "c089b4eb"));
    try expectError(error.TrellisShardStampMismatch, dec.checkShardTable("pair1-w16-v1", v3.digest));
    const old = format.Decode{ .codebook = .pair1, .window = .w18 };
    try expectError(error.TrellisShardStampMismatch, old.checkShardTable(v3.name, v3.digest));
    try old.checkShardTable(null, null);
    try expectError(error.TrellisCodebookTableRateMissing, specFromConfigJson(t.allocator, json ++ "1.875}}"));
    try expectError(error.TrellisCodebookTableRateMissing, specFromConfigJson(t.allocator, json ++ "5.125}}"));
    try expectError(error.TrellisCodebookTableWindowMismatch, specFromConfigJson(t.allocator, header ++ v3.digest ++ "\",\"window\":16,\"k\":2}}"));
    try expectError(error.TrellisCodebookTableWindowMismatch, specFromConfigJson(t.allocator, header ++ v3.digest ++ "\",\"window\":\"16+18\",\"k\":3}}"));
    try expectError(error.TrellisCodebookTableDigestMismatch, specFromConfigJson(t.allocator, header ++ "c089b4eb\",\"window\":18,\"k\":3}}"));
    for (16..129) |n| {
        const rate: format.Rate = .{ .n = @intCast(n) };
        const valid = n >= 32 and n <= 80 and n % 2 == 0;
        try t.expectEqual(valid, rate.in(spec.rates));
        try t.expectEqual(valid, dec.pairForRate(rate) != null);
        try t.expectEqual(valid, format.int8WeightScale(dec, rate) != null);
        try t.expectEqual(n >= 44 and n <= 64 and n % 2 == 0, old.pairForRate(rate) != null);
    }
}

test "pair1-v2 reuses the middle rows and cannot be loaded as an inference pack" {
    const t = std.testing;
    const table = codebook_tables.lookup("pair1-v2") orelse return error.TestUnexpectedResult;
    try t.expectEqualStrings("8ce0c41f", table.digest);
    try t.expectEqualStrings(table.digest, &codebook_tables.digestOfTable(table));
    try t.expectEqual(@as(usize, 33), table.rows.len);
    for (0..33) |i| {
        const rate: format.Rate = .{ .n = 16 + 2 * @as(u32, @intCast(i)) };
        const row = table.row(rate).?;
        if (rate.n > 24 and rate.n < 48) try t.expectEqual(codebook_tables.lookup("pair1-w16-v1").?.row(rate).?, row);
    }
    try expectError(error.TrellisCodebookTableUndecodable, specFromConfigJson(t.allocator,
        \\{"expert_quant":{"format":"stq","k":2.5,"codebook":"pair1","window":16,"codebook_table":"pair1-v2","codebook_digest":"8ce0c41f"}}
    ));
}

test "an STQ pack names its table, and every rate the table has a row for is its own" {
    const t = std.testing;
    const spec1 = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"spec1\",\"window\":15" ++ SPEC1_TABLE ++ "}}");
    try t.expectEqual(format.Codebook.spec1, spec1.codebook);
    try t.expectEqual(@as(u32, 40), spec1.rate.n);
    const pair1 = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":3,\"codebook\":\"pair1\",\"window\":16" ++ PAIR1_TABLE ++ "}}");
    try t.expectEqual(format.Codebook.pair1, pair1.codebook);
    for ([_]u32{ 24, 32, 36, 48, 64 }) |n| try t.expect((format.Rate{ .n = n }).in(pair1.rates));
    for ([_]u32{ 16, 22, 66, 128 }) |n| try t.expect(!(format.Rate{ .n = n }).in(pair1.rates));
    for ([_]u32{ 16, 22, 66, 128 }) |n| try t.expect((format.Rate{ .n = n }).in(spec1.rates));
    try t.expect(!(format.Rate{ .n = 14 }).in(spec1.rates) and !(format.Rate{ .n = 130 }).in(spec1.rates));
    // Another codebook's spec names no rate set: every rate up to the ceiling is its own.
    try t.expect((format.Rate{ .n = 36 }).in((try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"exl3\",\"k\":3,\"codebook\":\"mcg\"}}")).rates));
}

test "an STQ spec1 pack decodes its table at every window the engine admits for MCG, pair1 only at its own" {
    const t = std.testing;
    for (std.enums.values(format.Window)) |w| {
        var buf: [256]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"expert_quant\":{{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"spec1\",\"window\":{f}{s}}}}}", .{ std.json.fmt(w.jsonValue(), .{}), SPEC1_TABLE });
        if (w == .w18 or w == .w16_18) {
            try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, raw));
            continue;
        }
        const spec = try specFromConfigJson(t.allocator, raw);
        try t.expectEqual(w, spec.window);
        try t.expectEqual(@as(?u8, codebook_tables.indexOf("spec1-w15")), spec.table);
    }
    const absent = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"spec1\"" ++ SPEC1_TABLE ++ "}}");
    try t.expectEqual(format.Window.w16, absent.window);
    const w16_table = ",\"codebook_table\":\"spec1-w16\",\"codebook_digest\":\"a8acacfc\"";
    const named = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":3,\"codebook\":\"spec1\",\"window\":8" ++ w16_table ++ "}}");
    try t.expectEqual(@as(?u8, codebook_tables.indexOf("spec1-w16")), named.table);
    try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"spec1\",\"window\":7" ++ SPEC1_TABLE ++ "}}"));
    try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"spec1\",\"window\":17" ++ SPEC1_TABLE ++ "}}"));
    try expectError(error.TrellisCodebookTableWindowMismatch, specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"pair1\",\"window\":15" ++ PAIR1_TABLE ++ "}}"));
    try t.expectEqual(@as(?u8, null), (try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"exl3\",\"k\":3,\"codebook\":\"mcg\"}}")).table);
}

test "an STQ std1 pack names the std1 table and decodes it at every window" {
    const t = std.testing;
    for (std.enums.values(format.Window)) |w| {
        var buf: [256]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"expert_quant\":{{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"std1\",\"window\":{f}{s}}}}}", .{ std.json.fmt(w.jsonValue(), .{}), STD1_TABLE });
        if (w == .w18 or w == .w16_18) {
            try expectError(error.TrellisWindowUnsupported, specFromConfigJson(t.allocator, raw));
            continue;
        }
        const spec = try specFromConfigJson(t.allocator, raw);
        try t.expectEqual(format.Codebook.std1, spec.codebook);
        try t.expectEqual(w, spec.window);
        try t.expectEqual(@as(?u8, codebook_tables.indexOf("std1")), spec.table);
    }
}

test "an STQ pack with a missing, foreign or legacy table is refused by name" {
    const t = std.testing;
    const spec1_head = "{\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"spec1\",\"window\":15";
    const pair1_head = "{\"expert_quant\":{\"format\":\"stq\",\"k\":2,\"codebook\":\"pair1\"";
    const D = ",\"codebook_digest\":";
    for ([_]struct { raw: []const u8, want: anyerror }{
        .{ .raw = spec1_head ++ "}}", .want = error.TrellisCodebookTableUnknown },
        .{ .raw = spec1_head ++ ",\"codebook_table\":\"spec1-w15-v2\"" ++ D ++ "\"c5dba171\"}}", .want = error.TrellisCodebookTableUnknown },
        .{ .raw = spec1_head ++ ",\"codebook_table\":\"spec1-w15\"" ++ D ++ "\"00000000\"}}", .want = error.TrellisCodebookTableDigestMismatch },
        .{ .raw = spec1_head ++ STD1_TABLE ++ "}}", .want = error.TrellisCodebookTableCodebookMismatch },
        .{ .raw = spec1_head ++ PAIR1_TABLE ++ "}}", .want = error.TrellisCodebookTableCodebookMismatch },
        .{ .raw = pair1_head ++ ",\"window\":15" ++ PAIR1_TABLE ++ "}}", .want = error.TrellisCodebookTableWindowMismatch },
        .{ .raw = spec1_head ++ SPEC1_TABLE ++ ",\"beta_multiplier\":2215386935,\"beta_mask\":2415824848}}", .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = spec1_head ++ ",\"beta_multiplier\":2215386935,\"beta_mask\":2415824848}}", .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = pair1_head ++ ",\"cantona_scale\":4096,\"cantona_constants\":[]}}", .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = spec1_head ++ ",\"codebook_table\":\"spec1-w15\"" ++ D ++ "\"2ac2594d\"}}", .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = spec1_head ++ ",\"codebook_table\":\"spec1-w16\"" ++ D ++ "\"753ffa03\"}}", .want = error.TrellisCodebookTableLegacyConfig },
        .{ .raw = "{\"expert_quant\":{\"format\":\"stq\",\"k\":1,\"codebook\":\"pair1\"" ++ PAIR1_TABLE ++ "}}", .want = error.TrellisCodebookTableRateMissing },
        .{ .raw = "{\"expert_quant\":{\"format\":\"stq\",\"k\":4.5,\"codebook\":\"std1\",\"window\":15" ++ STD1_TABLE ++ "}}", .want = error.TrellisCodebookTableRateMissing },
        .{ .raw = "{\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\"" ++ SPEC1_TABLE ++ "}}", .want = error.TrellisCodebookTableCodebookMismatch },
    }) |c| try expectError(c.want, specFromConfigJson(t.allocator, c.raw));
}

// A pack still naming a pre-rename codec or table is rewritten by sashimi's migrate tool, never read.
test "a config naming a codec or table by a name from before STD1, SPEC1 and PAIR1 is refused as a legacy config" {
    const t = std.testing;
    const tables = [_][]const u8{ SPEC1_TABLE, PAIR1_TABLE, STD1_TABLE };
    const cases = [_]struct { fmt: []const u8, codebook: []const u8, window: []const u8, table: usize }{
        .{ .fmt = "exl3", .codebook = "beta", .window = "15", .table = 0 },
        .{ .fmt = "stq", .codebook = "beta", .window = "15", .table = 0 },
        .{ .fmt = "stq", .codebook = "sushi1", .window = "15", .table = 0 },
        .{ .fmt = "stq", .codebook = "s1", .window = "15", .table = 0 },
        .{ .fmt = "exl3", .codebook = "s1", .window = "15", .table = 0 },
        .{ .fmt = "exs", .codebook = "s1", .window = "15", .table = 0 },
        .{ .fmt = "stq", .codebook = "dd1", .window = "16", .table = 1 },
        .{ .fmt = "exl3", .codebook = "dd1", .window = "16", .table = 1 },
        .{ .fmt = "exs", .codebook = "dd1", .window = "16", .table = 1 },
        .{ .fmt = "stq", .codebook = "cantona", .window = "16", .table = 1 },
        .{ .fmt = "exl3", .codebook = "cantona", .window = "16", .table = 1 },
        .{ .fmt = "exs", .codebook = "cantona", .window = "16", .table = 1 },
        // The new names under the old format are as stale as the old names.
        .{ .fmt = "exl3", .codebook = "spec1", .window = "15", .table = 0 },
        .{ .fmt = "exl3", .codebook = "pair1", .window = "16", .table = 1 },
        .{ .fmt = "exl3", .codebook = "std1", .window = "15", .table = 2 },
        .{ .fmt = "exs", .codebook = "std1", .window = "15", .table = 2 },
    };
    for (cases) |c| {
        const raw = try std.fmt.allocPrint(t.allocator, "{{\"expert_quant\":{{\"format\":\"{s}\",\"k\":2.5,\"codebook\":\"{s}\",\"window\":{s}{s}}}}}", .{ c.fmt, c.codebook, c.window, tables[c.table] });
        defer t.allocator.free(raw);
        try expectError(error.TrellisCodebookTableLegacyConfig, specFromConfigJson(t.allocator, raw));
    }
    // A current codebook over a table that went by an old name.
    for ([_][]const u8{ "s1-w15", "s1-w16", "s1-global", "sushi1-global", "beta-global-v1", "beta-w15-v1", "dd1-w16-v1", "cantona-w16-v1" }) |old| {
        for ([_][]const u8{ "spec1", "std1", "pair1" }) |cb| {
            const raw = try std.fmt.allocPrint(t.allocator, "{{\"expert_quant\":{{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"{s}\",\"window\":15,\"codebook_table\":\"{s}\",\"codebook_digest\":\"c5dba171\"}}}}", .{ cb, old });
            defer t.allocator.free(raw);
            try expectError(error.TrellisCodebookTableLegacyConfig, specFromConfigJson(t.allocator, raw));
        }
    }
    // STQ is for the codebooks that name a table; MCG, MUL1 and ALPHA stay EXL3.
    try expectError(error.ExpertLayoutUnsupported, specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"k\":2.5,\"codebook\":\"mcg\"}}"));
    try expectError(error.ExpertLayoutUnsupported, specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"exq\",\"k\":2.5,\"codebook\":\"mcg\"}}"));
}

test "a table layer whose bank rate the table has no row for is refused at load" {
    var plan = GroupLayout.init(128, 128, .{ .n = 48 });
    plan.rates = codebook_tables.lookup("std1").?.rates();
    _ = try plan.add("gate_proj.trellis", &.{ 1, 8, 8, 32 }, .u16);
    _ = try plan.add("up_proj.trellis", &.{ 1, 8, 8, 48 }, .u16);
    try expectError(error.TrellisCodebookTableRateMissing, plan.add("down_proj.trellis", &.{ 1, 8, 8, 16 }, .u16));
    // Each rate group's banks are checked against the table on their own.
    var grouped = GroupLayout.init(128, 128, .{ .n = 48 });
    grouped.rates = codebook_tables.lookup("std1").?.rates();
    _ = try grouped.add("gate_proj.g0.trellis", &.{ 1, 8, 8, 32 }, .u16);
    _ = try grouped.add("gate_proj.g1.trellis", &.{ 2, 8, 8, 48 }, .u16);
    try expectError(error.TrellisCodebookTableRateMissing, grouped.add("up_proj.g1.trellis", &.{ 2, 8, 8, 16 }, .u16));
}

pub const admitTopK = types.admitTopK;

pub const trellisAdmitted = types.trellisAdmitted;

test "exl3 top-k above reduce-bank is a named refusal" {
    try admitTopK(10);
    try admitTopK(16);
    try admitTopK(32);
    try expectError(error.TrellisTopKExceedsReduceBank, admitTopK(33));
}

test "exl3 expert_quant admits integer and fractional K under every served codebook and refuses the rest" {
    const t = std.testing;
    const cases = [_]struct { text: []const u8, n: u32 }{
        .{ .text = "2", .n = 32 },
        .{ .text = "2.5", .n = 40 },
        .{ .text = "2.75", .n = 44 },
        .{ .text = "3", .n = 48 },
        .{ .text = "3.5", .n = 56 },
        .{ .text = "4", .n = 64 },
    };
    for (cases) |c| {
        for (std.enums.values(format.Codebook)) |cb| {
            var buf: [256]u8 = undefined;
            const keys = switch (cb) {
                .spec1 => ",\"window\":15" ++ SPEC1_TABLE,
                .std1 => ",\"window\":15" ++ STD1_TABLE,
                .pair1 => PAIR1_TABLE,
                else => "",
            };
            const fmt = if (cb.hasTable()) "stq" else "exl3";
            const raw = try std.fmt.bufPrint(&buf, "{{\"expert_quant\":{{\"format\":\"{s}\",\"k\":{s},\"codebook\":\"{s}\"{s}}}}}", .{ fmt, c.text, @tagName(cb), keys });
            const ok = try std.json.parseFromSlice(std.json.Value, t.allocator, raw, .{});
            defer ok.deinit();
            const spec = try parseExpertQuant(ok.value.object);
            try t.expectEqual(c.n, spec.rate.n);
            try t.expectEqual(cb, spec.codebook);
        }
    }
    // 2.3 is not a multiple of 1/16; 4.5 and 6 are off the served range.
    for ([_][]const u8{ "2.3", "8.125", "9", "0.875", "2.0625" }) |bad| {
        var buf: [96]u8 = undefined;
        const raw = try std.fmt.bufPrint(&buf, "{{\"expert_quant\":{{\"format\":\"exl3\",\"k\":{s},\"codebook\":\"mul1\"}}}}", .{bad});
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, raw, .{});
        defer parsed.deinit();
        try expectError(error.ExpertLayoutUnsupported, parseExpertQuant(parsed.value.object));
    }
    const bad_cb = try std.json.parseFromSlice(std.json.Value, t.allocator,
        \\{"expert_quant":{"format":"exl3","k":4,"codebook":"mul2"}}
    , .{});
    defer bad_cb.deinit();
    try expectError(error.ExpertLayoutUnsupported, parseExpertQuant(bad_cb.value.object));
    const missing = try std.json.parseFromSlice(std.json.Value, t.allocator, "{}", .{});
    defer missing.deinit();
    try expectError(error.ExpertLayoutUnsupported, parseExpertQuant(missing.value.object));
}

test "exl3 a layer may pack below the rate the config bills, never above it" {
    const t = std.testing;
    const E: u32 = 256;
    const h: u32 = 4096;
    const i: u32 = 2048;
    const k4: format.Rate = .{ .n = 64 };
    const shape = struct {
        fn at(n: c_int) [4]c_int {
            return .{ @intCast(E), @intCast(h / 16), @intCast(i / 16), n };
        }
    }.at;
    // A pack whose tail layers carry more bits than its body: the config bills
    // the widest, so a narrower layer admits and a wider one cannot.
    try t.expect(trellisAdmitted(&shape(64), E, h, i, k4));
    try t.expect(trellisAdmitted(&shape(40), E, h, i, k4));
    try t.expect(!trellisAdmitted(&shape(64), E, h, i, .{ .n = 40 }));
    try t.expect(!trellisAdmitted(&shape(41), E, h, i, k4));
    try t.expect(!trellisAdmitted(&shape(64), E, h, h, k4));
}

test {
    _ = policy;
    _ = format;
    _ = pack;
    _ = kernels;
    _ = @import("kernel_source.zig");
    _ = project_rows;
    _ = @import("sorted_windows.zig");
    _ = codebook_tables;
    _ = trunk;
    _ = stq_bank;
    _ = stq_embed;
    _ = group_layout;
}

test "exl3 Sushi CPU config and packed shapes admit K1 through K8" {
    const t = std.testing;
    for (0..145) |n| {
        const k = @as(f64, @floatFromInt(n)) / 16;
        const admitted = n >= 16 and n <= 128 and n % 2 == 0;
        try t.expectEqual(admitted, rateFromConfigK(.{ .float = k }) != null);
        try t.expectEqual(admitted, trellisAdmitted(&.{ 2, 8, 16, @intCast(n) }, 2, 128, 256, .{ .n = 128 }));
        if (!admitted) continue;
        for ([_][]const u8{ "mul1", "mcg", "alpha", "andonly" }) |cb| {
            const raw = try std.fmt.allocPrint(t.allocator, "{{\"expert_quant\":{{\"format\":\"exl3\",\"k\":{d},\"codebook\":\"{s}\"}}}}", .{ k, cb });
            defer t.allocator.free(raw);
            try t.expectEqual(@as(u32, @intCast(n)), (try specFromConfigJson(t.allocator, raw)).rate.n);
        }
        if (n > 16) try t.expect(!trellisAdmitted(&.{ 2, 8, 16, @intCast(n) }, 2, 128, 256, .{ .n = @intCast(n - 2) }));
    }
    for ([_]i64{ 1, 2, 3, 4, 5, 6, 7, 8 }) |k| try t.expectEqual(@as(u32, @intCast(k * 16)), rateFromConfigK(.{ .integer = k }).?.n);
}

test "sushi coder layouts validate groups route slots and bill stored bytes" {
    const t = std.testing;
    var plan = GroupLayout.init(128, 128, .{ .n = 64 });
    for ([_]u32{ 2, 1 }, 0..) |e, g| {
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
            var buf: [96]u8 = undefined;
            const n: u32 = @intCast(32 + 16 * ((g + p) % 3));
            _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g{d}.trellis", .{ proj, g }), &.{ e, 8, 8, n }, .u16);
            _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g{d}.suh", .{ proj, g }), &.{ e, 128 }, .f16);
            _ = try plan.add(try std.fmt.bufPrint(&buf, "{s}_proj.g{d}.svh", .{ proj, g }), &.{ e, 128 }, .f16);
        }
    }
    try plan.finish(3, 2, false, 512);
    try t.expectEqual(@as(usize, 2), plan.count);
    try t.expectEqual(@as(u64, 3 * (8 * 8 * (32 + 48 + 64) * 2 + 3 * 256 * 2)), plan.bytes);
    try t.expectEqual(@as(u32, 1), (try plan.locate(2)).group);
    try t.expectEqual(@as(u32, 0), (try plan.locate(2)).local);
    try t.expectEqual(@as(u32, 1), (try plan.locate(1)).local);
    try expectError(error.ExpertOutOfRange, plan.locate(3));
    try expectError(error.TrellisRouterWidthMismatch, plan.finish(4, 2, false, 512));
    try expectError(error.TrellisTopKExceedsExperts, plan.finish(3, 4, false, 512));
    try expectError(error.TrellisRaggedStreamingUnsupported, plan.finish(3, 2, true, 512));
}

test "sushi coder layouts refuse malformed missing mixed and unsupported groups" {
    var plan = GroupLayout.init(128, 128, .{ .n = 64 });
    try expectError(error.TrellisGroupNameInvalid, plan.add("gate_proj.g01.trellis", &.{ 1, 8, 8, 32 }, .u16));
    try expectError(error.TrellisGeometry, plan.add("gate_proj.g0.trellis", &.{ 1, 8, 8, 33 }, .u16));
    try expectError(error.TrellisGroupGeometry, plan.add("gate_proj.g0.trellis", &.{ 0, 8, 8, 32 }, .u16));
    try expectError(error.TrellisGroupGeometry, plan.add("gate_proj.g0.suh", &.{ 1, 64 }, .f16));
    _ = try plan.add("gate_proj.g1.trellis", &.{ 1, 8, 8, 32 }, .u16);
    try expectError(error.TrellisGroupMissing, plan.finish(1, 1, false, 512));
    try expectError(error.TrellisGroupGeometry, plan.add("up_proj.g1.trellis", &.{ 2, 8, 8, 32 }, .u16));
    try expectError(error.TrellisMixedGroupLayout, plan.add("gate_proj.trellis", &.{ 1, 8, 8, 32 }, .u16));
    try expectError(error.TrellisGroupDtype, plan.add("up_proj.g1.suh", &.{ 1, 128 }, .u16));
    try expectError(error.TrellisGroupNameInvalid, plan.add("gate_proj.g32.trellis", &.{ 1, 8, 8, 32 }, .u16));
}

/// Routed SwiGLU of a rate-grouped layer, in `moe`'s shapes and dtype. Decode and verify rows fold
/// `shared` (with `shared_gate`: the bf16 `sigmoid(gate) * shared`) into the finish reduce where the
/// uniform chain does (`1..DECODE_ROWS_MAX` rows); otherwise the tail runs as separate ops.
pub fn moeRagged(s: mlx.mlx_stream, x: mlx.mlx_array, rb: *const Ragged, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool, shared: ?mlx.mlx_array, shared_gate: ?mlx.mlx_array) anyerror!mlx.mlx_array {
    try dec.requireTable();
    kernels.setDecodeParams(dec);
    const xsh = mlx.getShape(x);
    const xd = mlx.mlx_array_dtype(x);
    const D = xsh[xsh.len - 1];
    const rows: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(D))));
    const K = mlx.getShape(inds)[mlx.getShape(inds).len - 1];
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, D }, 2, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, inds, &[_]c_int{rows * K}, 1, s));
    var slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots);
    try mlx.check(mlx.mlx_astype(&slots, flat, .uint32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_reshape(&sc, scores, &[_]c_int{rows * K}, 1, s));
    const decode = rows <= kernels.DECODE_ROWS_MAX or verify_rows;
    const shared_fits = decode and rows >= 1 and rows <= kernels.DECODE_ROWS_MAX and if (shared) |v| sharedMatchesRows(v, xsh, rows, D) else false;
    const fold = if (shared_gate) |g| shared_fits and xd == .bfloat16 and mlx.mlx_array_dtype(shared.?) == .bfloat16 and
        mlx.mlx_array_dtype(g) == .bfloat16 and sharedGateMatchesRows(g, xsh, rows) else shared_fits and mlx.mlx_array_dtype(shared.?) == xd;
    const y = if (decode)
        try rate_groups.moeDecodeClampedWith(s, x2, rb, slots, sc, K, xd, if (fold) shared.? else null, if (fold) shared_gate else null, 0, .{
            .routed_nax_off = !wideVerifyOn(s, rows),
        })
    else
        try rate_groups.moePrefill(s, x2, rb, slots, sc, K);
    defer _ = mlx.mlx_array_free(y);
    // One owner: a return of `routed` itself hands it out and leaves the defer an empty handle.
    var routed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(routed);
    try mlx.check(mlx.mlx_reshape(&routed, y, xsh.ptr, xsh.len, s));
    if (mlx.mlx_array_dtype(routed) != xd) {
        var c = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&c, routed, xd, s));
        _ = mlx.mlx_array_free(routed);
        routed = c;
    }
    const value = shared orelse {
        const whole = routed;
        routed = mlx.mlx_array_new();
        return whole;
    };
    if (fold) {
        const whole = routed;
        routed = mlx.mlx_array_new();
        return whole;
    }
    if (shared_gate) |logit| if (try mlx.engine.fusedChain(mlx.engine.chains.sigmoid_gated_add, s, &.{ routed, logit, value })) |out| return out;
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    if (shared_gate) |logit| {
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, logit, s));
        try mlx.check(mlx.mlx_multiply(&gated, sig, value, s));
    } else try mlx.check(mlx.mlx_array_set(&gated, value));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, routed, gated, s));
    return out;
}

pub fn moeGroups(s: mlx.mlx_stream, x: mlx.mlx_array, banks: []const Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: format.Decode, verify_rows: bool) anyerror!mlx.mlx_array {
    if (banks.len == 0) return error.TrellisGroupMissing;
    if (banks.len == 1) return moe(s, x, banks[0], inds, scores, dec, verify_rows);
    var total = mlx.mlx_array{ .ctx = null };
    defer if (total.ctx != null) {
        _ = mlx.mlx_array_free(total);
    };
    var offset: c_int = 0;
    const zero = try host_side.made(mlx.mlx_array_new_int(0));
    defer _ = mlx.mlx_array_free(zero);
    for (banks) |bank| {
        const count = mlx.getShape(bank.gate.trellis)[0];
        const lo = try host_side.made(mlx.mlx_array_new_int(offset));
        defer _ = mlx.mlx_array_free(lo);
        const hi = try host_side.made(mlx.mlx_array_new_int(offset + count));
        defer _ = mlx.mlx_array_free(hi);
        var lower = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lower);
        try mlx.check(mlx.mlx_greater_equal(&lower, inds, lo, s));
        var upper = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(upper);
        try mlx.check(mlx.mlx_less(&upper, inds, hi, s));
        var mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask);
        try mlx.check(mlx.mlx_logical_and(&mask, lower, upper, s));
        var shifted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shifted);
        try mlx.check(mlx.mlx_subtract(&shifted, inds, lo, s));
        var local = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(local);
        try mlx.check(mlx.mlx_where(&local, mask, shifted, zero, s));
        var weight = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(weight);
        try mlx.check(mlx.mlx_where(&weight, mask, scores, zero, s));
        const partial = try moeOutput(s, x, bank, local, weight, dec, verify_rows, .float32, null, null);
        defer _ = mlx.mlx_array_free(partial);
        var wide = mlx.mlx_array_new();
        defer if (wide.ctx != null) {
            _ = mlx.mlx_array_free(wide);
        };
        try mlx.check(mlx.mlx_astype(&wide, partial, .float32, s));
        if (total.ctx == null) {
            total = wide;
            wide = .{ .ctx = null };
        } else {
            var sum = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, total, wide, s));
            _ = mlx.mlx_array_free(total);
            total = sum;
        }
        offset += count;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, total, mlx.mlx_array_dtype(x), s));
    return out;
}

fn moeMixedDecode(s: mlx.mlx_stream, x: mlx.mlx_array, bank: Bank, slots: mlx.mlx_array, scores: mlx.mlx_array, topk: c_int, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    const hidden = mlx.getShape(x)[1];
    const rows = mlx.getShape(x)[0];
    const inter = mlx.getShape(bank.gate.trellis)[2] * 16;
    const nslots = rows * topk;
    const g = bank.gate;
    const u = bank.up;
    const d = bank.down;
    const gate = try kernels.pairGemv(s, x, g.suh, g.suh, g.trellis, g.trellis, slots, hidden, inter, nslots, topk, 0);
    defer _ = mlx.mlx_array_free(gate[0]);
    defer _ = mlx.mlx_array_free(gate[1]);
    const up = try kernels.pairGemv(s, x, u.suh, u.suh, u.trellis, u.trellis, slots, hidden, inter, nslots, topk, 0);
    defer _ = mlx.mlx_array_free(up[0]);
    defer _ = mlx.mlx_array_free(up[1]);
    const inner = try kernels.downGemvFusedMid(s, gate[0], up[0], d.trellis, g.svh, u.svh, d.suh, slots, inter, hidden, nslots);
    defer _ = mlx.mlx_array_free(inner);
    return kernels.downFinishReduce(s, inner, d.svh, slots, scores, hidden, rows, topk, dtype);
}

fn validationZeros(shape: []const c_int, dtype: mlx.mlx_dtype) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, dtype, mlx.gpuStream()));
    return out;
}

test "GLM clamped EXL3 rejects malformed banks before kernel dispatch" {
    const s = mlx.gpuStream();
    const trellis = try validationZeros(&.{ 2, 8, 8, 36 }, .uint16);
    defer _ = mlx.mlx_array_free(trellis);
    const scales = try validationZeros(&.{ 2, 128 }, .float16);
    defer _ = mlx.mlx_array_free(scales);
    const x = try validationZeros(&.{ 1, 1, 128 }, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const ids = try validationZeros(&.{ 1, 1, 1 }, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const scores = try validationZeros(&.{ 1, 1, 1 }, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const projection = Proj{ .trellis = trellis, .suh = scales, .svh = scales };
    const valid = Bank{ .gate = projection, .up = projection, .down = projection };
    const Case = struct { target: enum { x, ids, scores, gate, up, down, suh, svh }, shape: []const c_int, dtype: mlx.mlx_dtype, dtype_error: bool = false };
    for ([_]Case{
        .{ .target = .x, .shape = &.{ 1, 1, 127 }, .dtype = .bfloat16 },
        .{ .target = .x, .shape = &.{ 1, 1, 128 }, .dtype = .int32, .dtype_error = true },
        .{ .target = .ids, .shape = &.{ 1, 1, 1 }, .dtype = .float32, .dtype_error = true },
        .{ .target = .scores, .shape = &.{ 1, 1, 2 }, .dtype = .float32 },
        .{ .target = .scores, .shape = &.{ 1, 1, 1 }, .dtype = .uint32, .dtype_error = true },
        .{ .target = .gate, .shape = &.{ 2, 16, 8, 36 }, .dtype = .uint16 },
        .{ .target = .up, .shape = &.{ 2, 8, 16, 36 }, .dtype = .uint16 },
        .{ .target = .down, .shape = &.{ 2, 8, 16, 36 }, .dtype = .uint16 },
        .{ .target = .up, .shape = &.{ 3, 8, 8, 36 }, .dtype = .uint16 },
        .{ .target = .gate, .shape = &.{ 2, 8, 8, 35 }, .dtype = .uint16 },
        .{ .target = .gate, .shape = &.{ 2, 8, 8, 36 }, .dtype = .int16, .dtype_error = true },
        .{ .target = .suh, .shape = &.{ 2, 129 }, .dtype = .float16 },
        .{ .target = .svh, .shape = &.{ 2, 129 }, .dtype = .float16 },
        .{ .target = .suh, .shape = &.{ 2, 128 }, .dtype = .bfloat16, .dtype_error = true },
    }) |c| {
        const bad = try validationZeros(c.shape, c.dtype);
        defer _ = mlx.mlx_array_free(bad);
        var bank = valid;
        var xv = x;
        var iv = ids;
        var sv = scores;
        switch (c.target) {
            .x => xv = bad,
            .ids => iv = bad,
            .scores => sv = bad,
            .gate => bank.gate.trellis = bad,
            .up => bank.up.trellis = bad,
            .down => bank.down.trellis = bad,
            .suh => bank.gate.suh = bad,
            .svh => bank.gate.svh = bad,
        }
        try expectError(if (c.dtype_error) error.BadTrellisDtype else error.BadTrellisShape, moeClamped(s, xv, bank, iv, sv, .{ .codebook = .mcg, .window = .w12 }, 10));
    }
}

test {
    _ = coop_rows2;
}

test {
    _ = rate_groups;
    _ = @import("expert_trellis_kernels_test.zig");
    _ = @import("rate_groups_test.zig");
    _ = linear;
    _ = trunk_gemm;
    _ = @import("geometry_5120x2304_test.zig");
}

test {
    _ = prefill_grid;
    _ = side_cache;
}

test "a host Decode that names std1 without its table is refused by name" {
    const E = 4;
    const D = 128;
    const n = 32;
    var words: [E * (D / 16) * (D / 16) * n]u16 = @splat(0);
    var scale: [E * D]u16 = @splat(format.f32ToF16Bits(0.5));
    const trellis = mlx.mlx_array_new_data(&words, &[_]c_int{ E, D / 16, D / 16, n }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis);
    const suh = mlx.mlx_array_new_data(&scale, &[_]c_int{ E, D }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const proj: Proj = .{ .trellis = trellis, .suh = suh, .svh = suh };
    const bank: Bank = .{ .gate = proj, .up = proj, .down = proj };
    var xh: [D]u16 = @splat(format.f32ToF16Bits(0.1));
    const x = mlx.mlx_array_new_data(&xh, &[_]c_int{ 1, 1, D }, 3, .float16);
    defer _ = mlx.mlx_array_free(x);
    const ids_h = [_]u32{ 1, 3 };
    const sc_h = [_]f32{ 0.6, 0.4 };
    const ids = mlx.mlx_array_new_data(&ids_h, &[_]c_int{ 1, 1, 2 }, 3, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const sc = mlx.mlx_array_new_data(&sc_h, &[_]c_int{ 1, 1, 2 }, 3, .float32);
    defer _ = mlx.mlx_array_free(sc);
    const s = mlx.gpuStream();
    // mlx-serve builds Decode{ .codebook, .window } from the Spec, without the table.
    for ([_]format.Codebook{ .std1, .spec1 }) |cb| {
        const host: format.Decode = .{ .codebook = cb, .window = .w15 };
        try expectError(error.TrellisCodebookTableUnknown, moe(s, x, bank, ids, sc, host, false));
        try expectError(error.TrellisCodebookTableUnknown, moeClamped(s, x, bank, ids, sc, host, 10));
    }
}

test "adaptive expert offsets preserve padding and use each projection's rate" {
    const original = [_]u32{ 32, 48, 64, 0, 100, 200, 300, 0, 96, 80, 32, 1, 10000, 20000, 30000, 0 };
    var pm = original;
    var packed_meta = original;
    try rate_groups.shiftExpertMeta(&pm, true, 16, 8);
    try rate_groups.shiftExpertMeta(&packed_meta, false, 16, 8);
    try std.testing.expectEqualSlices(u32, &.{ 32, 48, 64, 0, 2148, 3272, 300, 0, 96, 80, 32, 1, 16144, 25120, 30000, 0 }, &pm);
    try std.testing.expectEqualSlices(u32, &.{ 32, 48, 64, 0, 100, 200, 4396, 0, 96, 80, 32, 1, 10000, 20000, 32048, 0 }, &packed_meta);
}

test "adaptive resident source requires each address component for its layout" {
    const Rule = rate_groups_kernels.ResidentRules;
    const cases = .{
        .{ Rule{ .pack_pair = true }, "(size_t)OT + ot; SGS * OT * PACKED_W", "(size_t)OT_STRIDE + OT_LO + ot; SGS * OT_STRIDE * PACKED_W" },
        .{ Rule{ .shared_nax_pair = true }, "(size_t)tk0 * OT + ot0; - tk0) * OT * PACKED_W", "(size_t)tk0 * OT_STRIDE + OT_LO + ot0; - tk0) * OT_STRIDE * PACKED_W" },
        .{ Rule{ .down = true, .pm_down = .grouped }, "(size_t)IT + sg", "(size_t)OT_STRIDE + OT_LO + sg" },
        .{ Rule{ .down = true, .pm_down = .ungrouped }, "(size_t)IT + (tk0 + sg)", "(size_t)OT_STRIDE + OT_LO + (tk0 + sg)" },
        .{ Rule{ .down = true, .mid = true }, "(size_t)eid * (size_t)(IDIM) + base", "(size_t)eid * (size_t)(OT_STRIDE * 16u) + OT_LO * 16u + base" },
    };
    inline for (cases) |case| {
        const src = try rate_groups_kernels.residentBody(std.testing.allocator, case[1], case[0]);
        defer std.testing.allocator.free(src);
        try std.testing.expectEqualStrings(case[2], src);
        try expectError(error.RateGroupSourceAnchor, rate_groups_kernels.residentBody(std.testing.allocator, case[1][1..], case[0]));
    }
}

test "adaptive mixed GEMV sources validate pack and pair-major anchors" {
    const rg = rate_groups_kernels;
    for ([_]bool{ false, true }) |pm| {
        for ([_]rg.Kind{ .pair, .down, .pair_prepared, .down_prepared }) |kind| {
            for ([_]c_int{ 0, 2 }) |group| {
                if (group != 0 and (kind == .pair or kind == .down)) continue;
                const classes = [_]rg.RateClass{.{ .gate = 64, .up = if (kind.isDown()) 0 else 64 }};
                for ([_]bool{ false, true }) |lowreg| {
                    if (lowreg and (group != 2 or kind != .pair_prepared)) continue;
                    const body = try rg.mixedText(std.testing.allocator, kind, &classes, 0, group, pm, lowreg);
                    defer std.testing.allocator.free(body);
                    const shifted = try rg.residentBody(std.testing.allocator, body, .mixed(kind, group, !pm, pm));
                    defer std.testing.allocator.free(shifted);
                }
            }
        }
    }
}

test "pair1 window 18 keeps the compiled rows and restricts every bank" {
    const t = std.testing;
    const head = "{\"expert_quant\":{\"format\":\"stq\",\"codebook\":\"pair1\",\"window\":18,\"k\":";
    const spec = try specFromConfigJson(t.allocator, head ++ "2.75" ++ PAIR1_TABLE ++ "}}");
    try t.expectEqual(format.Window.w18, spec.window);
    try t.expect(!(format.Rate{ .n = 42 }).in(spec.rates));
    try t.expect((format.Rate{ .n = 64 }).in(spec.rates));
    try expectError(error.TrellisCodebookTableRateMissing, specFromConfigJson(t.allocator, head ++ "2.625" ++ PAIR1_TABLE ++ "}}"));
    try shardStampAgrees(spec, "2.75", "pair1", "18");
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(spec, "2.625", "pair1", "18"));
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(spec, "2.75", "pair1", "16"));
}

test "pair1 window 16+18 resolves every admitted rate and validates layer stamps" {
    const t = std.testing;
    const head = "{\"expert_quant\":{\"format\":\"stq\",\"codebook\":\"pair1\",\"window\":\"16+18\",\"k\":";
    const spec = try specFromConfigJson(t.allocator, head ++ "4" ++ PAIR1_TABLE ++ "}}");
    try t.expectEqual(format.Window.w16_18, spec.window);
    for (12..33) |i| {
        const rate: format.Rate = .{ .n = @intCast(i * 2) };
        try t.expect(rate.in(spec.rates));
        const expected: format.Window = if (i <= 23) .w16 else .w18;
        try t.expectEqual(expected, spec.window.effectiveForRate(rate));
        var buf: [16]u8 = undefined;
        const k = rate.kText(&buf);
        try shardStampAgrees(spec, k, "pair1", expected.text());
        try expectError(error.TrellisShardStampMismatch, shardStampAgrees(spec, k, "pair1", if (i <= 23) "18" else "16"));
    }
    try shardStampAgrees(spec, "3", "pair1", "16+18");
    try shardStampAgrees(spec, null, "pair1", "16+18");
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(spec, "2.75", "pair1", "16+18"));
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(spec, "1", "pair1", "16"));
}

test "shardStampAgrees rejects out-of-table rates for pair1 w16 and std1 w15" {
    const t = std.testing;
    const pair1_spec = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"codebook\":\"pair1\",\"window\":16,\"k\":3" ++ PAIR1_TABLE ++ "}}");
    try shardStampAgrees(pair1_spec, "1.5", "pair1", "16");
    try shardStampAgrees(pair1_spec, "3", "pair1", "16");
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(pair1_spec, "1", "pair1", "16"));
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(pair1_spec, "1.375", "pair1", "16"));

    const std1_spec = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"stq\",\"codebook\":\"std1\",\"window\":15,\"k\":3" ++ STD1_TABLE ++ "}}");
    try shardStampAgrees(std1_spec, "1.5", "std1", "15");
    try shardStampAgrees(std1_spec, "3", "std1", "15");
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(std1_spec, "1", "std1", "15"));
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(std1_spec, "1.375", "std1", "15"));

    // Untabled codebooks carry spec.rates == null and still admit every valid rate up to spec.rate.n.
    const mcg_spec = try specFromConfigJson(t.allocator, "{\"expert_quant\":{\"format\":\"exl3\",\"codebook\":\"mcg\",\"window\":16,\"k\":3}}");
    try shardStampAgrees(mcg_spec, "1", "mcg", "16");
    try expectError(error.TrellisShardStampMismatch, shardStampAgrees(mcg_spec, "3.5", "mcg", "16"));
}

test {
    _ = sources.policy;
    _ = sources.format;
    _ = sources.codebook_tables;
    _ = sources.kernels_source_fused;
    _ = sources.rate_groups_kernels;
}
