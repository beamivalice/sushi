//! A decode row's (or a verify block's, up to eight rows, each row its own bytes) absorbed MLA products over `kv_b` as stored (BF16), each value widened in the register: the query
//! into the latent (`q_nope · W_k`, MLX's `gemv_t` over the widened weight) and the attended latent out (`u_lat · W_vᵀ`,
//! MLX's `gemv`). Each keeps the thread layout and f32 accumulation order of the MLX kernel the engine picks for the
//! f32 product at these shapes (`gemv.h`: `GEMVTKernel` bm1 bn4 sm8 sn4 tm4 tn4, `GEMVKernel` bm4 bn1 sm1 sn32 tm4
//! tn4), so each output is the bytes of the product over the f32 copy, which the weight then never needs.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const nax_gate = @import("../nax_gate.zig");
const nax_msl = @import("hy4_absorb_nax_msl.zig");
const kcfg = @import("hy4_row.zig");
const kernel_contracts = @import("kernel_contracts.zig");

/// `out[h, n] = Σ_k q[h, k] · W[h·ROWS + k, n]`: `q` [H, NOPE] f32, `W` = kv_b [H·ROWS, LAT] BF16. `gemv_t`'s tile: NSG
/// simdgroups of 8 x 4 lanes, 4 inputs by 4 outputs a thread, NSG · 16 outputs a threadgroup.
const msl = @import("msl.zig").absorb;
pub const q_source = msl.q_source;
pub const v_source = msl.v_source;
pub const v_source_gated = msl.v_source_gated;
pub const sigmoid_header = msl.sigmoid_header;
pub const q_sg_source = msl.q_sg_source;
pub const v_sg_source = msl.v_sg_source;
pub const v_sg_gated_source = msl.v_sg_gated_source;
pub const v_sg_prepared_into_source = msl.v_sg_prepared_into_source;

var q_kernel: ?api.Kernel = null;
var v_kernel: ?api.Kernel = null;
var v_gated_kernel: ?api.Kernel = null;
var q_sg_kernel: ?api.Kernel = null;
var v_sg_kernel: ?api.Kernel = null;
var v_sg_gated_kernel: ?api.Kernel = null;
var v_sg_prepared_into_kernel: ?api.Kernel = null;

fn getKernel(slot: *?api.Kernel, name: []const u8, inputs: []const []const u8, source: [:0]const u8, header: [:0]const u8, ensure_row_contiguous: bool) !api.Kernel {
    if (slot.*) |k| return k;
    const k = try api.createKernel(name, inputs, &.{"out"}, source, header, ensure_row_contiguous, false);
    slot.* = k;
    return k;
}

/// The geometry of one layer's `kv_b` [heads · (nope + v), latent].
pub const Geometry = @import("hy4_forward_types.zig").AbsorbGeometry;
pub const max_rows: c_int = kernel_contracts.Absorb.max_rows;
pub const joined_max_rows: c_int = @import("sushi_trellis").project_rows.NAX_ROWS_MAX;

fn appliesCap(s: api.Stream, kv_b: Arr, g: Geometry, rows: c_int, cap: c_int) bool {
    return api.streamIsGpu(s) and api.dtype(kv_b) == .bfloat16 and
        kernel_contracts.Absorb.fits(.{
            .heads = g.heads,
            .nope = g.nope,
            .v = g.v,
            .latent = g.latent,
            .rows = rows,
            .max_rows_cap = cap,
            .mode = .gemv,
        });
}

/// Whether the products run here: one to `max_rows` rows, a BF16 `kv_b`, a GPU stream, and shapes on the tiles MLX picks for them
/// (`gemv_t` with 8 x 4 lanes, under 8192 inputs; `gemv` with 4 x 4 rows a simdgroup, more than 64 inputs and under 4096
/// rows, fewer inputs than 16 times its rows).
pub fn applies(s: api.Stream, kv_b: Arr, g: Geometry, rows: c_int) bool {
    return appliesCap(s, kv_b, g, rows, max_rows);
}

/// Whether a joined/grouped tick of `rows` rows (up to `joined_max_rows`, tiled in `max_rows`-row chunks) runs here.
pub fn appliesJoined(s: api.Stream, kv_b: Arr, g: Geometry, rows: c_int) bool {
    return appliesCap(s, kv_b, g, rows, joined_max_rows);
}

/// The simdgroups a `gemv_t` threadgroup spans for `out` outputs (MLX's `bn`).
fn gemvTSimdgroups(out: c_int) c_int {
    return kernel_contracts.Absorb.gemvTSimdgroups(out);
}

const Key = struct { g: Geometry, rows: c_int, qs: c_int, out_cols: c_int, groups_x: c_int, simdgroups: c_int, gated: bool = false, row_major: bool = false };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const g = k.g;
    if (k.gated) {
        try cfg.addOutput(&.{ k.rows, g.heads * k.out_cols }, .float32);
    } else if (k.row_major) {
        try cfg.addOutput(&.{ k.rows, g.heads, k.out_cols }, .float32);
    } else {
        try cfg.addOutput(&.{ g.heads, k.rows, k.out_cols }, .float32);
    }
    const rt: c_int = @min(k.rows, max_rows);
    const r_tiles: c_int = @divTrunc(k.rows + rt - 1, rt);
    cfg.grid = .{ 32 * k.groups_x, k.simdgroups, g.heads * r_tiles };
    cfg.group = .{ 32, k.simdgroups, 1 };
    try cfg.addTemplate("NSG", .{ .int = k.simdgroups });
    try cfg.addTemplate("TW", .{ .dtype = .bfloat16 });
    try cfg.addTemplate("HEADS", .{ .int = g.heads });
    try cfg.addTemplate("ROWS", .{ .int = g.nope + g.v });
    try cfg.addTemplate("NOPE", .{ .int = g.nope });
    try cfg.addTemplate("VDIM", .{ .int = g.v });
    try cfg.addTemplate("LAT", .{ .int = g.latent });
    try cfg.addTemplate("QS", .{ .int = k.qs });
    try cfg.addTemplate("R", .{ .int = k.rows });
    try cfg.addTemplate("RT", .{ .int = rt });
    try cfg.addTemplate("ROW_MAJOR", .{ .boolean = k.row_major });
    return cfg;
}

fn run(_: api.Stream, kernel: api.Kernel, inputs: []const Arr, g: Geometry, out_cols: c_int, groups_x: c_int, simdgroups: c_int, gated: bool, row_major: bool) !Arr {
    // The vector's [H, T, width] (a plain row [1, K] is one head's one row).
    const sh = api.getShape(inputs[1]);
    const rows: c_int = if (sh.len == 3) sh[1] else 1;
    if (rows < 1) return error.Hy4AbsorbRows;
    const cfg = try cfgs.get(.{ .g = g, .rows = rows, .qs = sh[sh.len - 1], .out_cols = out_cols, .groups_x = groups_x, .simdgroups = simdgroups, .gated = gated, .row_major = row_major }, build);
    return api.launch1(kernel, inputs, cfg);
}

/// The query's first `nope` dims of each of `q`'s [H, T, ≥ nope] f32 rows (strided along H/T, contiguous along last
/// axis; a rope part past them is not read) into the latent through `kv_b`'s key rows: [H, T, latent] f32.
pub fn queryLatent(s: api.Stream, q_nope: Arr, kv_b: Arr, g: Geometry) !Arr {
    const sh = api.getShape(q_nope);
    if (sh.len == 3 and useJoinedNax(g, sh[1])) return launchQuery(q_nope, kv_b, g, true, false);
    const k = try getKernel(&q_kernel, "sushi_hy4_absorb_q", &.{ "kvb", "q" }, q_source, "", false);
    const bn = gemvTSimdgroups(g.latent);
    return run(s, k, &.{ kv_b, q_nope }, g, g.latent, @divExact(g.latent, bn * 16), bn, false, false);
}

/// `queryLatent` laid out row-major [T, H, latent] f32.
pub fn queryLatentRows(s: api.Stream, q_nope: Arr, kv_b: Arr, g: Geometry) !Arr {
    const sh = api.getShape(q_nope);
    if (sh.len == 3 and useJoinedNax(g, sh[1])) return launchQuery(q_nope, kv_b, g, true, true);
    const k = try getKernel(&q_kernel, "sushi_hy4_absorb_q", &.{ "kvb", "q" }, q_source, "", false);
    const bn = gemvTSimdgroups(g.latent);
    return run(s, k, &.{ kv_b, q_nope }, g, g.latent, @divExact(g.latent, bn * 16), bn, false, true);
}

/// `u_lat` [H, T, latent] f32 out through `kv_b`'s value rows: [H, T, v] f32.
pub fn valueOut(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry) !Arr {
    const k = try getKernel(&v_kernel, "sushi_hy4_absorb_v", &.{ "kvb", "u" }, v_source, "", false);
    return run(s, k, &.{ kv_b, u_lat }, g, g.v, @divExact(g.v, 16), 4, false, false);
}

fn valueOutGatedAppliesCap(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, cap: c_int) bool {
    const us = api.getShape(u_lat);
    const gs = api.getShape(gate);
    const gd = api.dtype(gate);
    return us.len == 3 and us[0] == g.heads and us[2] == g.latent and appliesCap(s, kv_b, g, us[1], cap) and
        gs.len == 2 and gs[0] == us[1] and gs[1] == g.heads * g.v and (gd == .bfloat16 or gd == .float32);
}

/// Whether `valueOutGated` takes 1..`max_rows` rows: `valueOut`'s shapes and a BF16 or f32 gate as wide as the heads' values.
pub fn valueOutGatedApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr) bool {
    return valueOutGatedAppliesCap(s, u_lat, kv_b, g, gate, max_rows);
}

/// Whether `valueOutGated` takes 1..`joined_max_rows` rows for a joined/grouped tick.
pub fn valueOutGatedJoinedApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr) bool {
    return valueOutGatedAppliesCap(s, u_lat, kv_b, g, gate, joined_max_rows);
}

/// `valueOut` with the attention output gate in the same launch: each value times `σ(gate)`, written [T, H·v] as `W_o`
/// reads it. Joined NAX rounds activations to BF16. GEMV matches `valueOut` then `hy4_chain.gated`.
pub fn valueOutGated(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr) !Arr {
    const sh = api.getShape(u_lat);
    if (sh.len == 3 and useJoinedNax(g, sh[1])) return launchGated(u_lat, kv_b, g, gate, true);
    const k = try getKernel(&v_gated_kernel, "sushi_hy4_absorb_v_gated", &.{ "kvb", "u", "gate" }, v_source_gated, sigmoid_header, false);
    return run(s, k, &.{ kv_b, u_lat, gate }, g, g.v, @divExact(g.v, 16), 4, true, false);
}

/// Whether the wide-span absorb kernels serve a span of `rows` rows: BF16 `kv_b`,
/// wider than the decode/verify GEMV cap, and dimensions aligned to the BM=64/BN=64/BK=16 tiles.
pub fn wideSgApplies(s: api.Stream, kv_b: Arr, g: Geometry, rows: c_int) bool {
    return api.streamIsGpu(s) and api.dtype(kv_b) == .bfloat16 and
        kernel_contracts.Absorb.fits(.{
            .heads = g.heads,
            .nope = g.nope,
            .v = g.v,
            .latent = g.latent,
            .rows = rows,
            .mode = .wide_sg,
        });
}

/// Whether `valueOutWideSgGated` / `valueOutWideSgGatedInto` serves `u_lat`, `kv_b`, `gate`, and optional `dst`.
pub fn wideSgGatedApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, dst: ?Arr) bool {
    const us = api.getShape(u_lat);
    const gs = api.getShape(gate);
    const gd = api.dtype(gate);
    if (us.len != 3 or us[0] != g.heads or us[2] != g.latent or !wideSgApplies(s, kv_b, g, us[1])) return false;
    const ud = api.dtype(u_lat);
    if (ud != .float32 and !(ud == .bfloat16 and useNax(g, us[1]))) return false;
    if (gs.len != 2 or gs[0] != us[1] or gs[1] != g.heads * g.v or (gd != .bfloat16 and gd != .float32)) return false;
    if (dst) |d| {
        if (!api.isStream(s)) return false;
        const ds = api.getShape(d);
        const dd = api.dtype(d);
        return ds.len == 2 and ds[1] == gs[1] and (dd == .bfloat16 or dd == .float32);
    }
    return true;
}

/// Whether `valueOutWideSgPreparedInto` serves `u_lat`, `kv_b`, `gate`, `suh`, and `dst` (f16, 128-wide Hadamard).
pub fn wideSgPreparedIntoApplies(s: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, suh: Arr, dst: Arr) bool {
    if (!api.isStream(s)) return false;
    const us = api.getShape(u_lat);
    const gs = api.getShape(gate);
    const gd = api.dtype(gate);
    if (us.len != 3 or us[0] != g.heads or us[2] != g.latent) return false;
    if (!api.streamIsGpu(s) or api.dtype(kv_b) != .bfloat16) return false;
    if (!kernel_contracts.Absorb.fits(.{
        .heads = g.heads,
        .nope = g.nope,
        .v = g.v,
        .latent = g.latent,
        .rows = us[1],
        .mode = .wide_sg,
        .prepared_into = true,
    })) return false;
    const ud = api.dtype(u_lat);
    if (ud != .float32 and !(ud == .bfloat16 and useNax(g, us[1]))) return false;
    if (gs.len != 2 or gs[0] != us[1] or gs[1] != g.heads * g.v or (gd != .bfloat16 and gd != .float32)) return false;
    const ds = api.getShape(dst);
    return ds.len == 2 and ds[1] == gs[1] and api.dtype(dst) == .float16 and
        api.dtype(suh) == .float16 and api.size(suh) == @as(usize, @intCast(gs[1]));
}

const SgKind = enum { q, v, v_gated, v_prepared_into };
pub var nax_absorb_on = true;

var joined_nax_enabled: ?bool = null;

fn joinedNaxEnabled() bool {
    if (joined_nax_enabled) |enabled| return enabled;
    const raw = std.c.getenv("SUSHI_HY4_ABSORB_JOINED_NAX");
    const enabled = raw == null or @import("../io_util.zig").diagEnvValueOn(raw);
    joined_nax_enabled = enabled;
    return enabled;
}

fn useJoinedNax(g: Geometry, rows: c_int) bool {
    return rows > max_rows and joinedNaxEnabled() and naxAvailable(g);
}

fn useNax(g: Geometry, rows: c_int) bool {
    return rows >= 16 and naxAvailable(g);
}

fn naxAvailable(g: Geometry) bool {
    return nax_absorb_on and
        kernel_contracts.Absorb.fits(.{
            .heads = g.heads,
            .nope = g.nope,
            .v = g.v,
            .latent = g.latent,
            .mode = .nax,
        }) and nax_gate.verifyQmmNaxAvailable();
}

pub fn useWideNax(g: Geometry, rows: c_int) bool {
    return useNax(g, rows);
}

var nax_kernels: [4]?api.Kernel = @splat(null);
var nax_bf16_q_kernel: ?api.Kernel = null;
var nax_bf16_gated_kernel: ?api.Kernel = null;
var nax_bf16_prepared_kernel: ?api.Kernel = null;
const SgKey = struct { nax: bool, kind: SgKind, g: Geometry, rows: c_int, dst_rows: c_int = 0, out_dt: c_int = 0, row_major: bool = false, q_bf16: bool = false };
var sg_cfgs: kcfg.Cache(SgKey) = .{};

fn wideKernel(comptime kind: SgKind, nax: bool) !api.Kernel {
    if (!nax) return switch (kind) {
        .q => getKernel(&q_sg_kernel, "sushi_hy4_absorb_q_sg", &.{ "kvb", "q" }, q_sg_source, "", false),
        .v => getKernel(&v_sg_kernel, "sushi_hy4_absorb_v_sg", &.{ "kvb", "u" }, v_sg_source, "", false),
        .v_gated => getKernel(&v_sg_gated_kernel, "sushi_hy4_absorb_v_sg_gated", &.{ "kvb", "u", "gate", "row0" }, v_sg_gated_source, sigmoid_header, false),
        .v_prepared_into => getKernel(&v_sg_prepared_into_kernel, "sushi_hy4_absorb_v_sg_prepared_into", &.{ "kvb", "u", "gate", "suh", "row0" }, v_sg_prepared_into_source, sigmoid_header, false),
    };
    const slot = &nax_kernels[@backingInt(kind)];
    return switch (kind) {
        .q => getKernel(slot, "sushi_hy4_absorb_q_nax", &.{ "kvb", "q" }, nax_msl.q, nax_msl.header, false),
        .v => getKernel(slot, "sushi_hy4_absorb_v_nax", &.{ "kvb", "u" }, nax_msl.v, nax_msl.header, false),
        .v_gated => getKernel(slot, "sushi_hy4_absorb_v_nax_gated", &.{ "kvb", "u", "gate", "row0" }, nax_msl.gated, nax_msl.gated_header, false),
        .v_prepared_into => getKernel(slot, "sushi_hy4_absorb_v_nax_prepared_into", &.{ "kvb", "u", "gate", "suh", "row0" }, nax_msl.prepared, nax_msl.gated_header, false),
    };
}

fn naxGroupX(kind: SgKind, g: Geometry, rows: c_int) c_int {
    const cols = if (kind == .q) g.latent else g.v;
    const tile: c_int = if (kind == .v_gated) nax_msl.gated_rows else nax_msl.tile_rows;
    const tiles = @divTrunc(rows - 1, tile) + 1;
    // Narrow BN=64 (2 SGs/TG) doubles TG parallelism on small-R verify & TP2 (16/32 heads)
    // while keeping v_gated epilogue single-pass in 8 KiB TG SRAM.
    const narrow = switch (kind) {
        .v_gated => rows <= nax_msl.gated_rows,
        .q, .v => rows <= nax_msl.tile_rows and @divExact(cols, 128) * tiles * g.heads < 160,
        .v_prepared_into => false,
    };
    return if (narrow) 64 else 128;
}

fn buildSg(k: SgKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const g = k.g;
    switch (k.kind) {
        .q => {
            try cfg.addOutput(if (k.row_major) &.{ k.rows, g.heads, g.latent } else &.{ g.heads, k.rows, g.latent }, if (k.q_bf16) .bfloat16 else .float32);
            cfg.grid = .{ @divExact(g.latent, 64) * 128, @divTrunc(k.rows + 63, 64), g.heads };
            cfg.group = .{ 128, 1, 1 };
            try cfg.addTemplate("ROWS", .{ .int = g.nope + g.v });
            try cfg.addTemplate("NOPE", .{ .int = g.nope });
            try cfg.addTemplate("LAT", .{ .int = g.latent });
        },
        .v => {
            try cfg.addOutput(&.{ g.heads, k.rows, g.v }, .float32);
            cfg.grid = .{ @divExact(g.v, 64) * 128, @divTrunc(k.rows + 63, 64), g.heads };
            cfg.group = .{ 128, 1, 1 };
            try cfg.addTemplate("ROWS", .{ .int = g.nope + g.v });
            try cfg.addTemplate("NOPE", .{ .int = g.nope });
            try cfg.addTemplate("VDIM", .{ .int = g.v });
            try cfg.addTemplate("LAT", .{ .int = g.latent });
        },
        .v_gated => {
            const out_dt: api.Dtype = @fromBackingInt(@intCast(k.out_dt));
            try cfg.addOutput(&.{ k.dst_rows, g.heads * g.v }, out_dt);
            cfg.grid = .{ @divExact(g.v, 64) * 128, @divTrunc(k.rows + 63, 64), g.heads };
            cfg.group = .{ 128, 1, 1 };
            try cfg.addTemplate("OT", .{ .dtype = out_dt });
            try cfg.addTemplate("HEADS", .{ .int = g.heads });
            try cfg.addTemplate("ROWS", .{ .int = g.nope + g.v });
            try cfg.addTemplate("NOPE", .{ .int = g.nope });
            try cfg.addTemplate("VDIM", .{ .int = g.v });
            try cfg.addTemplate("LAT", .{ .int = g.latent });
        },
        .v_prepared_into => {
            try cfg.addOutput(&.{ k.dst_rows, g.heads * g.v }, .float16);
            cfg.grid = .{ @divExact(g.v, 128) * 256, @divTrunc(k.rows + 63, 64), g.heads };
            cfg.group = .{ 256, 1, 1 };
            try cfg.addTemplate("HEADS", .{ .int = g.heads });
            try cfg.addTemplate("ROWS", .{ .int = g.nope + g.v });
            try cfg.addTemplate("NOPE", .{ .int = g.nope });
            try cfg.addTemplate("VDIM", .{ .int = g.v });
            try cfg.addTemplate("LAT", .{ .int = g.latent });
        },
    }
    if (k.nax) {
        const cols = if (k.kind == .q) g.latent else g.v;
        const tile: c_int = if (k.kind == .v_gated) nax_msl.gated_rows else nax_msl.tile_rows;
        const tiles = @divTrunc(k.rows - 1, tile) + 1;
        // Flatten heads into Y for row-major queries so the shader can select the store stride without another FC.
        cfg.grid = if (k.row_major) .{ cols, tiles * g.heads, 1 } else .{ cols, tiles, g.heads };
        cfg.group = .{ naxGroupX(k.kind, g, k.rows), 1, 1 };
    }
    return cfg;
}

/// Wide-span `q_nope · W_k` (`[H, T, ≥ nope]` f32 × BF16 `kv_b` → `[H, T, latent]` f32).
pub fn queryLatentWideSg(_: api.Stream, q_nope: Arr, kv_b: Arr, g: Geometry) !Arr {
    const rows: c_int = api.getShape(q_nope)[1];
    return launchQuery(q_nope, kv_b, g, useNax(g, rows), false);
}

/// Same as `queryLatentWideSg`, writing BF16 directly on NAX for `single_pass` attention handoff (bit-exact).
pub fn queryLatentWideSgBf16(_: api.Stream, q_nope: Arr, kv_b: Arr, g: Geometry) !Arr {
    const rows: c_int = api.getShape(q_nope)[1];
    if (!useNax(g, rows)) return error.InvalidShape;
    const k = try getKernel(&nax_bf16_q_kernel, "sushi_hy4_absorb_q_nax_bf16", &.{ "kvb", "q" }, nax_msl.q_bf16, nax_msl.header, false);
    const cfg = try sg_cfgs.get(.{ .nax = true, .kind = .q, .g = g, .rows = rows, .q_bf16 = true }, buildSg);
    return api.launch1(k, &.{ kv_b, q_nope }, cfg);
}

fn launchQuery(q_nope: Arr, kv_b: Arr, g: Geometry, nax: bool, row_major: bool) !Arr {
    const rows = api.getShape(q_nope)[1];
    const k = try wideKernel(.q, nax);
    const cfg = try sg_cfgs.get(.{ .nax = nax, .kind = .q, .g = g, .rows = rows, .row_major = row_major }, buildSg);
    return api.launch1(k, &.{ kv_b, q_nope }, cfg);
}

/// Wide-span `u_lat · W_vᵀ` (`[H, T, latent]` f32 × BF16 `kv_b` → `[H, T, v]` f32).
pub fn valueOutWideSg(_: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry) !Arr {
    const rows: c_int = api.getShape(u_lat)[1];
    const nax = useNax(g, rows);
    const k = try wideKernel(.v, nax);
    const cfg = try sg_cfgs.get(.{ .nax = nax, .kind = .v, .g = g, .rows = rows }, buildSg);
    return api.launch1(k, &.{ kv_b, u_lat }, cfg);
}

/// Fused wide-span `u_lat · W_vᵀ ⊙ σ(gate)` → fresh `[T, H·v]` f32.
pub fn valueOutWideSgGated(_: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr) !Arr {
    const rows: c_int = api.getShape(u_lat)[1];
    return launchGated(u_lat, kv_b, g, gate, useNax(g, rows));
}

fn launchGated(u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, nax: bool) !Arr {
    const rows = api.getShape(u_lat)[1];
    const is_bf16 = api.dtype(u_lat) == .bfloat16;
    if (is_bf16 and !nax) return error.InvalidShape;
    const k = if (is_bf16)
        try getKernel(&nax_bf16_gated_kernel, "sushi_hy4_absorb_v_nax_gated_bf16", &.{ "kvb", "u", "gate", "row0" }, nax_msl.gated_bf16, nax_msl.gated_header, false)
    else
        try wideKernel(.v_gated, nax);
    const cfg = try sg_cfgs.get(.{ .nax = nax, .kind = .v_gated, .g = g, .rows = rows, .dst_rows = rows, .out_dt = @backingInt(api.Dtype.float32) }, buildSg);
    const rv = [_]i32{0};
    const row0 = try api.newData(&rv, &.{1}, .int32);
    defer api.free(row0);
    return api.launch1(k, &.{ kv_b, u_lat, gate, row0 }, cfg);
}

/// Fused wide-span `u_lat · W_vᵀ ⊙ σ(gate)` written directly into `dst[r0..r0+T, H·v]` in `dst`'s dtype (bf16/f32).
pub fn valueOutWideSgGatedInto(_: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, dst: Arr, r0: c_int) !void {
    const rows: c_int = api.getShape(u_lat)[1];
    const ds = api.getShape(dst);
    const nax = useNax(g, rows);
    const is_bf16 = api.dtype(u_lat) == .bfloat16;
    if (is_bf16 and !nax) return error.InvalidShape;
    const k = if (is_bf16)
        try getKernel(&nax_bf16_gated_kernel, "sushi_hy4_absorb_v_nax_gated_bf16", &.{ "kvb", "u", "gate", "row0" }, nax_msl.gated_bf16, nax_msl.gated_header, false)
    else
        try wideKernel(.v_gated, nax);
    const cfg = try sg_cfgs.get(.{ .nax = nax, .kind = .v_gated, .g = g, .rows = rows, .dst_rows = ds[0], .out_dt = @backingInt(api.dtype(dst)) }, buildSg);
    const rv = [_]i32{r0};
    const row0 = try api.newData(&rv, &.{1}, .int32);
    defer api.free(row0);
    api.free(try api.launchInto(k, &.{ kv_b, u_lat, gate, row0 }, cfg, dst));
}

/// Fused wide-span `u_lat · W_vᵀ ⊙ σ(gate)` + bf16 round + `suh` Hadamard-128 written directly into f16 `dst[r0..r0+T, H·v]`.
pub fn valueOutWideSgPreparedInto(_: api.Stream, u_lat: Arr, kv_b: Arr, g: Geometry, gate: Arr, suh: Arr, dst: Arr, r0: c_int) !void {
    const rows: c_int = api.getShape(u_lat)[1];
    const ds = api.getShape(dst);
    const nax = useNax(g, rows);
    const is_bf16 = api.dtype(u_lat) == .bfloat16;
    if (is_bf16 and !nax) return error.InvalidShape;
    const k = if (is_bf16)
        try getKernel(&nax_bf16_prepared_kernel, "sushi_hy4_absorb_v_nax_prepared_into_bf16", &.{ "kvb", "u", "gate", "suh", "row0" }, nax_msl.prepared_bf16, nax_msl.gated_header, false)
    else
        try wideKernel(.v_prepared_into, nax);
    const cfg = try sg_cfgs.get(.{ .nax = nax, .kind = .v_prepared_into, .g = g, .rows = rows, .dst_rows = ds[0] }, buildSg);
    const rv = [_]i32{r0};
    const row0 = try api.newData(&rv, &.{1}, .int32);
    defer api.free(row0);
    api.free(try api.launchInto(k, &.{ kv_b, u_lat, gate, suh, row0 }, cfg, dst));
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const expectError = @import("../test_expect.zig").expectError;
const Ops = @import("../tensor_ops.zig").Ops;

const rand_pool_len: usize = 16_381; // prime, coprime to all absorb/row dimensions
var f32_pool: [rand_pool_len]f32 = undefined;
var bf16_pool_005: [rand_pool_len]u16 = undefined;
var bf16_pool_unit: [rand_pool_len]u16 = undefined;
var rand_pools_ready = false;

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn ensureRandPools() void {
    if (rand_pools_ready) return;
    var prng = std.Random.DefaultPrng.init(0xab50_5eed_a11);
    const rnd = prng.random();
    for (&f32_pool, &bf16_pool_005, &bf16_pool_unit) |*fv, *b005, *bu| {
        const x: f32 = @floatCast(rnd.floatNorm(f64));
        fv.* = x;
        b005.* = f32ToBf16(@floatCast(@as(f64, x) * 0.05));
        bu.* = f32ToBf16(x);
    }
    rand_pools_ready = true;
}

fn tileFill(comptime T: type, out: []T, seed_len: usize) void {
    var filled = seed_len;
    while (filled < out.len) {
        const take = @min(filled, out.len - filled);
        @memcpy(out[filled..][0..take], out[0..take]);
        filled += take;
    }
}

fn fillFromPool(comptime T: type, out: []T, pool: *const [rand_pool_len]T, rnd: std.Random) void {
    const seed_len = @min(out.len, rand_pool_len);
    const off = rnd.uintLessThan(usize, rand_pool_len);
    const first = @min(seed_len, rand_pool_len - off);
    @memcpy(out[0..first], pool[off..][0..first]);
    if (first < seed_len) @memcpy(out[first..seed_len], pool[0 .. seed_len - first]);
    tileFill(T, out, seed_len);
}

fn randomBf16(gpa: std.mem.Allocator, rnd: std.Random, n: usize) ![]u16 {
    ensureRandPools();
    const out = try gpa.alloc(u16, n);
    fillFromPool(u16, out, &bf16_pool_005, rnd);
    return out;
}

fn randomBf16Unit(gpa: std.mem.Allocator, rnd: std.Random, n: usize) ![]u16 {
    ensureRandPools();
    const out = try gpa.alloc(u16, n);
    fillFromPool(u16, out, &bf16_pool_unit, rnd);
    return out;
}

fn randomF32(gpa: std.mem.Allocator, rnd: std.Random, n: usize) ![]f32 {
    ensureRandPools();
    const out = try gpa.alloc(f32, n);
    fillFromPool(f32, out, &f32_pool, rnd);
    return out;
}

extern "c" fn memcmp(s1: [*]const u8, s2: [*]const u8, n: usize) c_int;

fn expectSameBytesSlice(want: []const u8, got: []const u8) !void {
    if (want.len != got.len or (want.len != 0 and memcmp(want.ptr, got.ptr, want.len) != 0)) {
        try testing.expectEqualSlices(u8, want, got);
    }
}

fn expectSameBytesNoEval(got: Arr, want: Arr) !void {
    try testing.expectEqual(api.dtype(want), api.dtype(got));
    try testing.expectEqualSlices(c_int, api.getShape(want), api.getShape(got));
    const n = api.size(want);
    switch (api.dtype(want)) {
        .float32 => {
            const a = (try api.data(f32, want))[0..n];
            const b = (try api.data(f32, got))[0..n];
            try expectSameBytesSlice(std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
        },
        .bfloat16, .float16 => {
            const a = (try api.data(u16, want))[0..n];
            const b = (try api.data(u16, got))[0..n];
            try expectSameBytesSlice(std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
        },
        else => return error.UnsupportedDtype,
    }
}

/// Both products on random bytes, against the forward's composed f32 products over the widened `kv_b`, byte for byte.
fn parityCase(s: api.Stream, g: Geometry, seed: u64) !void {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const rows: usize = @intCast(g.heads * (g.nope + g.v));
    const lat: usize = @intCast(g.latent);
    const h: usize = @intCast(g.heads);
    const w_bits = try randomBf16(gpa, rnd, rows * lat);
    defer gpa.free(w_bits);
    const q_host = try randomF32(gpa, rnd, h * @as(usize, @intCast(g.nope + 64)));
    defer gpa.free(q_host);
    const u_host = try randomF32(gpa, rnd, h * lat);
    defer gpa.free(u_host);
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const kv_b = try o.own(try api.newData(w_bits.ptr, &.{ @intCast(rows), g.latent }, .bfloat16));
    // The query as the forward holds it: [H, 1, nope + rope], its nope part a view.
    const q = try o.own(try api.newData(q_host.ptr, &.{ g.heads, 1, g.nope + 64 }, .float32));
    const u = try o.own(try api.newData(u_host.ptr, &.{ g.heads, 1, g.latent }, .float32));
    const kvb = try o.reshape(try o.cast(kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
    const q_nope = try o.slice(q, 2, 0, g.nope);
    const want_q = try o.binary(.mm, q_nope, try o.slice(kvb, 1, 0, g.nope));
    const want_v = try o.binary(.mm, u, try o.transpose(try o.slice(kvb, 1, g.nope, g.nope + g.v), &.{ 0, 2, 1 }));
    const got_q = try o.own(try queryLatent(s, try o.contiguous(q_nope), kv_b, g));
    const got_v = try o.own(try valueOut(s, u, kv_b, g));
    try api.evalAll(&.{ got_q, want_q, got_v, want_v });
    try expectSameBytesNoEval(got_q, want_q);
    try expectSameBytesNoEval(got_v, want_v);
}

test "hy4 absorb: a decode row's query and value products over kv_b as stored are the f32 products' bytes, at the release's sliding and sparse heads and at the tiny's" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    try parityCase(es, .{ .heads = 64, .nope = 192, .v = 256, .latent = 512 }, 1);
    try parityCase(es, .{ .heads = 32, .nope = 192, .v = 256, .latent = 512 }, 2);
    try parityCase(es, .{ .heads = 8, .nope = 32, .v = 32, .latent = 128 }, 3);
}

fn blockGeomCase(s: api.Stream, g: Geometry, seed: u64) !void {
    const gpa = testing.allocator;
    const max_t: c_int = 8;
    const ts = [_]struct { t: c_int, lo: c_int }{
        .{ .t = 2, .lo = 0 },
        .{ .t = 6, .lo = 2 },
        .{ .t = 8, .lo = 0 },
    };
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const qk = g.nope + 64;
    const w_bits = try randomBf16(gpa, rnd, @intCast(g.heads * (g.nope + g.v) * g.latent));
    defer gpa.free(w_bits);
    const q_host = try randomF32(gpa, rnd, @intCast(g.heads * max_t * qk));
    defer gpa.free(q_host);
    const u_host = try randomF32(gpa, rnd, @intCast(g.heads * max_t * g.latent));
    defer gpa.free(u_host);
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const kv_b = try o.own(try api.newData(w_bits.ptr, &.{ g.heads * (g.nope + g.v), g.latent }, .bfloat16));
    const q_all = try o.own(try api.newData(q_host.ptr, &.{ g.heads, max_t, qk }, .float32));
    const u_all = try o.own(try api.newData(u_host.ptr, &.{ g.heads, max_t, g.latent }, .float32));
    try api.evalAll(&.{ kv_b, q_all, u_all });

    var q_refs: [max_t]Arr = undefined;
    var v_refs: [max_t]Arr = undefined;
    var to_eval: [max_t * 2 + ts.len * 2]Arr = undefined;
    var ev_n: usize = 0;
    for (0..@intCast(max_t)) |r| {
        const lo: c_int = @intCast(r);
        const q_nope = try o.contiguous(try o.slice(try o.slice(q_all, 1, lo, lo + 1), 2, 0, g.nope));
        const u_one = try o.slice(u_all, 1, lo, lo + 1);
        q_refs[r] = try o.own(try queryLatent(s, q_nope, kv_b, g));
        v_refs[r] = try o.own(try valueOut(s, u_one, kv_b, g));
        to_eval[ev_n] = q_refs[r];
        to_eval[ev_n + 1] = v_refs[r];
        ev_n += 2;
    }

    var q_gots: [ts.len]Arr = undefined;
    var v_gots: [ts.len]Arr = undefined;
    for (ts, 0..) |case, ti| {
        try testing.expect(applies(s, kv_b, g, case.t));
        const q_in = if (case.t == max_t and case.lo == 0) q_all else try o.slice(q_all, 1, case.lo, case.lo + case.t);
        const u_in = if (case.t == max_t and case.lo == 0) u_all else try o.slice(u_all, 1, case.lo, case.lo + case.t);
        const before = api.engine.stats().dispatches;
        q_gots[ti] = try o.own(try queryLatent(s, q_in, kv_b, g));
        v_gots[ti] = try o.own(try valueOut(s, u_in, kv_b, g));
        try testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - before);
        to_eval[ev_n] = q_gots[ti];
        to_eval[ev_n + 1] = v_gots[ti];
        ev_n += 2;
    }
    try api.evalAll(to_eval[0..ev_n]);

    const hu: usize = @intCast(g.heads);
    const lat: usize = @intCast(g.latent);
    const vu: usize = @intCast(g.v);
    for (ts, 0..) |case, ti| {
        const tu: usize = @intCast(case.t);
        const lou: usize = @intCast(case.lo);
        const q_got_data = try api.data(f32, q_gots[ti]);
        const v_got_data = try api.data(f32, v_gots[ti]);
        for (0..tu) |r| {
            const q_ref_data = try api.data(f32, q_refs[lou + r]);
            const v_ref_data = try api.data(f32, v_refs[lou + r]);
            for (0..hu) |h| {
                const q_off = (h * tu + r) * lat;
                const v_off = (h * tu + r) * vu;
                try expectSameBytesSlice(std.mem.sliceAsBytes(q_ref_data[h * lat ..][0..lat]), std.mem.sliceAsBytes(q_got_data[q_off..][0..lat]));
                try expectSameBytesSlice(std.mem.sliceAsBytes(v_ref_data[h * vu ..][0..vu]), std.mem.sliceAsBytes(v_got_data[v_off..][0..vu]));
            }
        }
    }
}

test "hy4 absorb: 2, 6 and 8 rows through queryLatent and valueOut in one launch equal each row alone through the one-row kernel, at H 64, 32 and the tiny's shapes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const geometries = [_]Geometry{
        .{ .heads = 64, .nope = 192, .v = 256, .latent = 512 },
        .{ .heads = 32, .nope = 192, .v = 256, .latent = 512 },
        .{ .heads = 8, .nope = 32, .v = 32, .latent = 128 },
    };
    for (geometries, 0..) |g, gi| {
        try blockGeomCase(es, g, 200 + gi);
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const g = geometries[0];
    const kv_b = try o.zeros(&.{ g.heads * (g.nope + g.v), g.latent }, .bfloat16);
    try testing.expect(!applies(es, kv_b, g, 9));
}

test "hy4 absorb: a decode row's value product gated in the same launch is the bytes of valueOut then the gate's launch, BF16 and f32 gate rows, at the release's 64 and 32 heads" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const chain = @import("hy4_chain.zig");
    const gpa = testing.allocator;
    for ([_]c_int{ 64, 32 }, 0..) |heads, ci| {
        const g: Geometry = .{ .heads = heads, .nope = 192, .v = 256, .latent = 512 };
        var prng = std.Random.DefaultPrng.init(0x9a7e + ci);
        const rnd = prng.random();
        const rows: usize = @intCast(g.heads * (g.nope + g.v));
        const w_bits = try randomBf16(gpa, rnd, rows * 512);
        defer gpa.free(w_bits);
        const u_host = try randomF32(gpa, rnd, @as(usize, @intCast(heads)) * 512);
        defer gpa.free(u_host);
        const gate_host = try randomF32(gpa, rnd, @as(usize, @intCast(heads)) * 256);
        defer gpa.free(gate_host);
        for (gate_host[0..4], [_]f32{ 0, -0.0, 120, -120 }) |*d, v| d.* = v;
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const kv_b = try o.own(try api.newData(w_bits.ptr, &.{ @intCast(rows), g.latent }, .bfloat16));
        const u = try o.own(try api.newData(u_host.ptr, &.{ g.heads, 1, g.latent }, .float32));
        const gate32 = try o.own(try api.newData(gate_host.ptr, &.{ 1, g.heads * g.v }, .float32));
        const gate_bf = try o.cast(gate32, .bfloat16);
        const value = try o.own(try valueOut(es, u, kv_b, g));
        try api.evalAll(&.{ kv_b, u, gate32, gate_bf, value });
        var wants: [2]Arr = undefined;
        var gots: [2]Arr = undefined;
        for ([_]Arr{ gate32, gate_bf }, 0..) |gate, gi| {
            wants[gi] = try o.own(try chain.gated(es, value, gate));
            try testing.expect(valueOutGatedApplies(es, u, kv_b, g, gate));
            const before = api.engine.stats().dispatches;
            gots[gi] = try o.own(try valueOutGated(es, u, kv_b, g, gate));
            try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        }
        try api.evalAll(&.{ wants[0], gots[0], wants[1], gots[1] });
        try expectSameBytesNoEval(gots[0], wants[0]);
        try expectSameBytesNoEval(gots[1], wants[1]);
    }
}

test "hy4 absorb: multi-row queryLatentRows (strided transposed input) and multi-row valueOutGated match single-row launches with GEMV or BF16 NAX inputs" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const chain = @import("hy4_chain.zig");
    const gpa = testing.allocator;
    const g: Geometry = .{ .heads = 64, .nope = 192, .v = 256, .latent = 512 };
    const qk = g.nope + 64;
    const max_t: c_int = 16;
    try testing.expect(!useJoinedNax(g, 8));
    try testing.expectEqual(nax_absorb_on and joinedNaxEnabled() and nax_gate.verifyQmmNaxAvailable(), useJoinedNax(g, 9));
    const ts = [_]c_int{ 4, 8, 9, 12, 16 };
    var prng = std.Random.DefaultPrng.init(0x51a7);
    const rnd = prng.random();
    const w_bits = try randomBf16(gpa, rnd, @intCast(g.heads * (g.nope + g.v) * g.latent));
    defer gpa.free(w_bits);
    const q_rm = try randomF32(gpa, rnd, @intCast(max_t * g.heads * qk));
    defer gpa.free(q_rm);
    const u_rm = try randomF32(gpa, rnd, @intCast(max_t * g.heads * g.latent));
    defer gpa.free(u_rm);
    const g_host = try randomF32(gpa, rnd, @intCast(max_t * g.heads * g.v));
    defer gpa.free(g_host);
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const kv_b = try o.own(try api.newData(w_bits.ptr, &.{ g.heads * (g.nope + g.v), g.latent }, .bfloat16));
    const q_rows_all = try o.own(try api.newData(q_rm.ptr, &.{ max_t, g.heads, qk }, .float32));
    const u_rows_all = try o.own(try api.newData(u_rm.ptr, &.{ max_t, g.heads, g.latent }, .float32));
    const gate_all = try o.cast(try o.own(try api.newData(g_host.ptr, &.{ max_t, g.heads * g.v }, .float32)), .bfloat16);
    const q_t_all = try o.transpose(q_rows_all, &.{ 1, 0, 2 });
    const u_t_all = try o.transpose(u_rows_all, &.{ 1, 0, 2 });
    try api.evalAll(&.{ kv_b, q_rows_all, u_rows_all, gate_all });

    var ql_refs: [max_t]Arr = undefined;
    var vg_refs: [max_t]Arr = undefined;
    var to_eval: [max_t * 2 + ts.len * 2]Arr = undefined;
    var ev_n: usize = 0;
    for (0..@intCast(max_t)) |r| {
        const ri: c_int = @intCast(r);
        const q_one = try o.contiguous(try o.slice(q_t_all, 1, ri, ri + 1));
        ql_refs[r] = try o.contiguous(try o.transpose(try o.own(try queryLatent(es, q_one, kv_b, g)), &.{ 1, 0, 2 }));
        const u_one = try o.contiguous(try o.slice(u_t_all, 1, ri, ri + 1));
        const g_one = try o.slice(gate_all, 0, ri, ri + 1);
        vg_refs[r] = try o.own(try chain.gated(es, try o.own(try valueOut(es, u_one, kv_b, g)), g_one));
        to_eval[ev_n] = ql_refs[r];
        to_eval[ev_n + 1] = vg_refs[r];
        ev_n += 2;
    }

    var ql_gots: [ts.len]Arr = undefined;
    var vg_gots: [ts.len]Arr = undefined;
    for (ts, 0..) |t, ti| {
        const q_rows = if (t == max_t) q_rows_all else try o.slice(q_rows_all, 0, 0, t);
        const q_t = try o.transpose(q_rows, &.{ 1, 0, 2 }); // strided [H, T, qk]
        const u_rows = if (t == max_t) u_rows_all else try o.slice(u_rows_all, 0, 0, t);
        const u_t = try o.transpose(u_rows, &.{ 1, 0, 2 }); // strided [H, T, LAT]
        const gate_bf = if (t == max_t) gate_all else try o.slice(gate_all, 0, 0, t);
        try testing.expect(appliesJoined(es, kv_b, g, t));
        try testing.expect(valueOutGatedJoinedApplies(es, u_t, kv_b, g, gate_bf));
        const before = api.engine.stats().dispatches;
        ql_gots[ti] = try o.own(try queryLatentRows(es, q_t, kv_b, g));
        vg_gots[ti] = try o.own(try valueOutGated(es, u_t, kv_b, g, gate_bf));
        try testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - before);
        to_eval[ev_n] = ql_gots[ti];
        to_eval[ev_n + 1] = vg_gots[ti];
        ev_n += 2;
    }
    try api.evalAll(to_eval[0..ev_n]);

    const ql_row: usize = @intCast(g.heads * g.latent);
    const vg_row: usize = @intCast(g.heads * g.v);
    for (ts, 0..) |t, ti| {
        const ql_got_data = try api.data(f32, ql_gots[ti]);
        const vg_got_data = try api.data(f32, vg_gots[ti]);
        for (0..@intCast(t)) |r| {
            const ql_ref_data = try api.data(f32, ql_refs[r]);
            const vg_ref_data = try api.data(f32, vg_refs[r]);
            if (useJoinedNax(g, t)) {
                for (ql_ref_data[0..ql_row], ql_got_data[r * ql_row ..][0..ql_row]) |ref, got| try testing.expectApproxEqAbs(ref, got, 0.01);
                for (vg_ref_data[0..vg_row], vg_got_data[r * vg_row ..][0..vg_row]) |ref, got| try testing.expectApproxEqAbs(ref, got, 0.01);
                continue;
            }
            try expectSameBytesSlice(std.mem.sliceAsBytes(ql_ref_data[0..ql_row]), std.mem.sliceAsBytes(ql_got_data[r * ql_row ..][0..ql_row]));
            try expectSameBytesSlice(std.mem.sliceAsBytes(vg_ref_data[0..vg_row]), std.mem.sliceAsBytes(vg_got_data[r * vg_row ..][0..vg_row]));
        }
    }
}

fn expectBf16Product(got: Arr, want: Arr) !void {
    try api.evalAll(&.{ got, want });
    try testing.expectEqual(api.Dtype.float32, api.dtype(got));
    try testing.expectEqualSlices(c_int, api.getShape(want), api.getShape(got));
    const n = api.size(want);
    const a = (try api.data(f32, want))[0..n];
    const b = (try api.data(f32, got))[0..n];
    for (a, b) |ref, val| try testing.expectApproxEqAbs(ref, val, 0.0001);
}

test "hy4 absorb wide SG: queryLatentWideSg, valueOutWideSg, valueOutWideSgGated/Into/PreparedInto match Steel with f32 SG or BF16 NAX inputs and byte-exact gates" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const saved = nax_absorb_on;
    defer nax_absorb_on = saved;
    nax_absorb_on = false;
    const chain = @import("hy4_chain.zig");
    const gpa = testing.allocator;

    const head_groups = [_]struct { heads: c_int, ts: []const c_int }{
        .{ .heads = 64, .ts = &.{ 12, 16, 61 } },
        .{ .heads = 32, .ts = &.{ 16, 128 } },
        .{ .heads = 16, .ts = &.{ 16, 61 } },
    };
    for (head_groups, 0..) |hg, hi| {
        const g: Geometry = .{ .heads = hg.heads, .nope = 192, .v = 256, .latent = 512 };
        const qk = g.nope + 64;
        const hv = g.heads * g.v;
        var prng = std.Random.DefaultPrng.init(0x7a1e + hi);
        const rnd = prng.random();
        const w_bits = try randomBf16(gpa, rnd, @intCast(g.heads * (g.nope + g.v) * g.latent));
        defer gpa.free(w_bits);
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const kv_b = try o.own(try api.newData(w_bits.ptr, &.{ g.heads * (g.nope + g.v), g.latent }, .bfloat16));
        const kvb = try o.reshape(try o.cast(kv_b, .float32), &.{ g.heads, g.nope + g.v, g.latent });
        const w_k = try o.slice(kvb, 1, 0, g.nope);
        const w_v = try o.slice(kvb, 1, g.nope, g.nope + g.v);
        const w_vt = try o.transpose(w_v, &.{ 0, 2, 1 });
        const suh_host = try randomF32(gpa, rnd, @intCast(hv));
        defer gpa.free(suh_host);
        const suh_f16 = try o.cast(try o.own(try api.newData(suh_host.ptr, &.{hv}, .float32)), .float16);

        for (hg.ts) |t| {
            var oi: Ops = .{ .s = es };
            defer oi.deinit();
            const q_host = try randomF32(gpa, rnd, @intCast(g.heads * (t + 32) * qk));
            defer gpa.free(q_host);
            const u_host = try randomF32(gpa, rnd, @intCast(g.heads * t * g.latent));
            defer gpa.free(u_host);
            const gate_bits = try randomBf16Unit(gpa, rnd, @intCast(t * hv));
            defer gpa.free(gate_bits);

            const q_full = try oi.own(try api.newData(q_host.ptr, &.{ g.heads, t + 32, qk }, .float32));
            // Non-zero offset strided slice along axis 1 (mirrors prefill span 2).
            const q_slice = try oi.slice(q_full, 1, 32, t + 32);
            const u_f32 = try oi.own(try api.newData(u_host.ptr, &.{ g.heads, t, g.latent }, .float32));
            const gate_bf = try oi.own(try api.newData(gate_bits.ptr, &.{ t, hv }, .bfloat16));

            try testing.expect(wideSgApplies(es, kv_b, g, t));
            try testing.expect(wideSgGatedApplies(es, u_f32, kv_b, g, gate_bf, null));

            const want_q = try oi.binary(.mm, try oi.slice(q_slice, 2, 0, g.nope), w_k);
            const got_q = try oi.own(try queryLatentWideSg(es, q_slice, kv_b, g));

            const want_v = try oi.binary(.mm, u_f32, w_vt);
            const got_v = try oi.own(try valueOutWideSg(es, u_f32, kv_b, g));

            const want_vg = try oi.own(try chain.gated(es, want_v, gate_bf));
            const got_vg = try oi.own(try valueOutWideSgGated(es, u_f32, kv_b, g, gate_bf));

            // GatedInto (BF16) at non-zero row offset r0 = 17.
            const total_rows: c_int = t + 25;
            const r0: c_int = 17;
            const dst_want = try oi.own(try api.zeros(&.{ total_rows, hv }, .bfloat16));
            const dst_got = try oi.own(try api.zeros(&.{ total_rows, hv }, .bfloat16));
            try testing.expect(wideSgGatedApplies(es, u_f32, kv_b, g, gate_bf, dst_got));
            try chain.gatedInto(es, want_v, gate_bf, dst_want, r0);
            try valueOutWideSgGatedInto(es, u_f32, kv_b, g, gate_bf, dst_got, r0);

            // PreparedInto (F16 Hadamard-128) at non-zero row offset r0 = 17.
            const prep_want = try oi.own(try api.zeros(&.{ total_rows, hv }, .float16));
            const prep_got = try oi.own(try api.zeros(&.{ total_rows, hv }, .float16));
            try testing.expect(wideSgPreparedIntoApplies(es, u_f32, kv_b, g, gate_bf, suh_f16, prep_got));
            try chain.gatedPreparedInto(es, want_v, gate_bf, suh_f16, prep_want, r0);
            try valueOutWideSgPreparedInto(es, u_f32, kv_b, g, gate_bf, suh_f16, prep_got, r0);

            try api.evalAll(&.{ got_q, want_q, got_v, want_v, got_vg, want_vg, dst_got, dst_want, prep_got, prep_want });
            try expectSameBytesNoEval(got_q, want_q);
            try expectSameBytesNoEval(got_v, want_v);
            try expectSameBytesNoEval(got_vg, want_vg);
            try expectSameBytesNoEval(dst_got, dst_want);
            try expectSameBytesNoEval(prep_got, prep_want);

            // With NAX off (`nax_absorb_on == false`), BF16 `u_lat` must be refused by applies and launchers.
            const bf_u_off = try oi.cast(u_f32, .bfloat16);
            try testing.expect(!wideSgGatedApplies(es, bf_u_off, kv_b, g, gate_bf, null));
            try testing.expect(!wideSgGatedApplies(es, bf_u_off, kv_b, g, gate_bf, dst_got));
            try testing.expect(!wideSgPreparedIntoApplies(es, bf_u_off, kv_b, g, gate_bf, suh_f16, prep_got));
            try expectError(error.InvalidShape, queryLatentWideSgBf16(es, q_slice, kv_b, g));
            try expectError(error.InvalidShape, valueOutWideSgGated(es, bf_u_off, kv_b, g, gate_bf));
            try expectError(error.InvalidShape, valueOutWideSgGatedInto(es, bf_u_off, kv_b, g, gate_bf, dst_got, r0));
            try expectError(error.InvalidShape, valueOutWideSgPreparedInto(es, bf_u_off, kv_b, g, gate_bf, suh_f16, prep_got, r0));

            if ((t == 16 or t == 61 or t == 128) and nax_gate.verifyQmmNaxAvailable()) {
                nax_absorb_on = true;
                defer nax_absorb_on = false;
                try testing.expect(useNax(g, t));
                const nax_q = try oi.own(try queryLatentWideSg(es, q_slice, kv_b, g));
                const v = try oi.own(try valueOutWideSg(es, u_f32, kv_b, g));
                // Isolate rounding in the product from the exact gate, destination and FWHT contracts.
                const gate = try oi.cast(gate_bf, .float32);
                const nax_vg = try oi.own(try valueOutWideSgGated(es, u_f32, kv_b, g, gate));
                const ref_vg = try oi.own(try chain.gated(es, v, gate));
                try chain.gatedInto(es, v, gate_bf, dst_want, r0);
                try valueOutWideSgGatedInto(es, u_f32, kv_b, g, gate_bf, dst_got, r0);
                try chain.gatedPreparedInto(es, v, gate_bf, suh_f16, prep_want, r0);
                try valueOutWideSgPreparedInto(es, u_f32, kv_b, g, gate_bf, suh_f16, prep_got, r0);
                try api.evalAll(&.{ nax_q, v, nax_vg, ref_vg, dst_got, dst_want, prep_got, prep_want });
                const compact_q = try oi.own(try queryLatentWideSgBf16(es, q_slice, kv_b, g));
                const rounded_q = try oi.cast(nax_q, .bfloat16);
                const compact_u = try oi.cast(u_f32, .bfloat16);
                try testing.expect(wideSgGatedApplies(es, compact_u, kv_b, g, gate, null));
                const compact_v = try oi.own(try valueOutWideSgGated(es, compact_u, kv_b, g, gate));
                const dst_compact = try oi.own(try api.zeros(&.{ total_rows, hv }, .bfloat16));
                try testing.expect(wideSgGatedApplies(es, compact_u, kv_b, g, gate_bf, dst_compact));
                try valueOutWideSgGatedInto(es, compact_u, kv_b, g, gate_bf, dst_compact, r0);
                const prep_compact = try oi.own(try api.zeros(&.{ total_rows, hv }, .float16));
                try testing.expect(wideSgPreparedIntoApplies(es, compact_u, kv_b, g, gate_bf, suh_f16, prep_compact));
                try valueOutWideSgPreparedInto(es, compact_u, kv_b, g, gate_bf, suh_f16, prep_compact, r0);
                try api.evalAll(&.{ compact_q, rounded_q, compact_v, dst_compact, prep_compact });
                try testing.expectEqualSlices(u16, try api.data(u16, rounded_q), try api.data(u16, compact_q));
                try expectSameBytesNoEval(compact_v, nax_vg);
                try expectSameBytesNoEval(dst_compact, dst_got);
                try expectSameBytesNoEval(prep_compact, prep_got);
                const qb = try oi.cast(try oi.cast(try oi.slice(q_slice, 2, 0, g.nope), .bfloat16), .float32);
                const ub = try oi.cast(try oi.cast(u_f32, .bfloat16), .float32);
                try expectBf16Product(nax_q, try oi.binary(.mm, qb, w_k));
                try expectBf16Product(v, try oi.binary(.mm, ub, w_vt));
                try expectSameBytesNoEval(nax_vg, ref_vg);
                try expectSameBytesNoEval(dst_got, dst_want);
                try expectSameBytesNoEval(prep_got, prep_want);
            }
        }
    }
}

test "hy4 absorb NAX dispatch: narrow BN=64 grid doubles TGs on verify & TP2 16/32 heads and lowers joined/wide thresholds" {
    const g64: Geometry = .{ .heads = 64, .nope = 192, .v = 256, .latent = 512 };
    const g32: Geometry = .{ .heads = 32, .nope = 192, .v = 256, .latent = 512 };
    const g16: Geometry = .{ .heads = 16, .nope = 192, .v = 256, .latent = 512 };

    // v_gated: BN=64 (group_x=64, 4 TGs/head) for R <= 32 across TP1 & TP2, BN=128 (group_x=128) for prefill R > 32.
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.v_gated, g64, 9));
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.v_gated, g64, 32));
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.v_gated, g32, 16));
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.v_gated, g16, 16));
    try testing.expectEqual(@as(c_int, 128), naxGroupX(.v_gated, g64, 33));
    try testing.expectEqual(@as(c_int, 128), naxGroupX(.v_gated, g16, 64));

    // q: BN=128 when H=64 already gives 256 TGs; BN=64 when H <= 32 (TP1 sparse / TP2 sliding & sparse) & R <= 64.
    try testing.expectEqual(@as(c_int, 128), naxGroupX(.q, g64, 16));
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.q, g32, 16));
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.q, g16, 16));
    try testing.expectEqual(@as(c_int, 64), naxGroupX(.q, g16, 64));
    try testing.expectEqual(@as(c_int, 128), naxGroupX(.q, g32, 65));

    // v_prepared_into always requires 128-wide Hadamard (4 SGs).
    try testing.expectEqual(@as(c_int, 128), naxGroupX(.v_prepared_into, g16, 16));
    try testing.expectEqual(@as(c_int, 128), naxGroupX(.v_prepared_into, g64, 64));

    // Joined NAX activates at R > max_rows (9..11 avoid 2x GEMV weight reads); wide NAX activates at R >= 16.
    try testing.expect(!useJoinedNax(g64, max_rows));
    try testing.expect(!useNax(g64, 15));
    try testing.expectEqual(naxAvailable(g16) and joinedNaxEnabled(), useJoinedNax(g16, max_rows + 1));
    try testing.expectEqual(naxAvailable(g16), useNax(g16, 16));
}
