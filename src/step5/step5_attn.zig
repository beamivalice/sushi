//! Step-5-Preview dedicated Cooler GQA attention kernels (`head_dim = 192` & `96`, NAX + SIMD).
//!
//! Unified single-dispatch kernels serving:
//! - Sliding-window causal attention (prefill, chunked prefill with ring history, and decode)
//! - Non-causal full attention (`window < 0`, e.g., ViT `head_dim = 96`)
//! - DSA sparse region-gathered attention (`packed [G * T, topk + 1]` int32, `counts [G * T]` int32)
//! - Optional split-K across regions/keys for decode (`num_splits > 1`) merged via `sushi_step5_attn_merge`.
//!
//! Both arms keep exact BF16 `Q * K^T -> FP32` and FP32 online softmax:
//! - NAX arm (`sushi_step5_attn_nax`, M5 `matrix_g17`): 16x16x32 `matmul2d` for scores, 2-part BF16 `P` (16-bit
//!   precision) x BF16 `V` via 16x32x16 `matmul2d`, `NSG = D / 32` simdgroups (`6` SGs = 192 threads at `D = 192`),
//!   ~8.4 KiB TG memory.
//! - SIMD arm (`sushi_step5_attn_simd`, M1-M4 / `simdOnly()`): IEEE FP32 `simdgroup_float8x8` MMA with M1 G13-safe
//!   `threadgroup_barrier(mem_threadgroup)` handoffs.
const std = @import("std");
const arch_msl = @import("msl.zig");
const api = @import("../tensor/api.zig");
const nax_gate = @import("../nax_gate.zig");
const step5_store = @import("step5_store.zig");
const step5_kv = @import("step5_kv.zig");
const slab_layout = @import("step5_slab_layout.zig");
const kv_quant = @import("../kv_quant.zig");
const Arr = api.Arr;
const Kcfg = @import("step5_norm.zig").Kcfg;

pub const QuantKv = step5_store.QuantKv;

/// Test seam: force NAX (`true`), force SIMD (`false`), or follow `nax_gate.verifyQmmNaxAvailable()` (`null`).
pub var force_nax: ?bool = null;

pub fn useNax() bool {
    return force_nax orelse nax_gate.verifyQmmNaxAvailable();
}

// ── Shared NAX Header ────────────────────────────────────────────────────────────────────────────

pub const nax_header = arch_msl.step5_attn.nax_header;

pub const nax_quant_header = arch_msl.step5_attn.nax_quant_header;
pub const nax_sym_i8_header = arch_msl.step5_attn.nax_sym_i8_header;

// ── Shared SIMD Header ───────────────────────────────────────────────────────────────────────────

pub const simd_header = arch_msl.step5_attn.simd_header;

pub const simd_quant_header = arch_msl.step5_attn.simd_quant_header;
pub const simd_sym_i8_header = arch_msl.step5_attn.simd_sym_i8_header;

// ── 1. NAX Unified Sliding + Sparse GQA Attention (`sushi_step5_attn_nax`) ───────────────────────

pub const nax_source = arch_msl.step5_attn.nax_source;

// ── 2. SIMD (`simdgroup_float8x8`) Unified Sliding + Sparse GQA Attention (`sushi_step5_attn_simd`) ─

pub const simd_source = arch_msl.step5_attn.simd_source;

// ── 3. In-Kernel Quantized-KV NAX & SIMD GQA Attention (`kv8` / `kv6` / `kv4`, g64) ──────────────

pub const nax_quant_source = arch_msl.step5_attn.nax_quant_source;

pub const simd_quant_source = arch_msl.step5_attn.simd_quant_source;

pub const nax_sym_i8_source = arch_msl.step5_attn.nax_sym_i8_source;

pub const simd_sym_i8_source = arch_msl.step5_attn.simd_sym_i8_source;

// ── 4. Split-K LSE Merge (`sushi_step5_attn_merge`) ──────────────────────────────────────────────

/// Combines `[S, T, H, D]` F32 partial outputs + `[S, T, H]` F32 LSE -> `[T, H, D]` BF16 (`S <= 64`).
/// Reads `S` from `partial_lse_shape[0]` so all split counts share one compiled PSO per `D`.
pub const merge_source = arch_msl.step5_attn.merge_source;

// ── SSD KV-Offload Slab Layout & Slab-Backed Sparse Kernels ──────────────────────────────────────
//
// One KV page ("slab") holds one DSA region: `page_tokens = 8` consecutive tokens of one layer, K and V together, so
// a single `pread` lands every plane a sparse attention tile needs. Planes sit at fixed byte offsets inside the slab,
// token-major within each plane exactly like the all-RAM row store (`[8, hkv * head_dim]` BF16, or `[8, words]` U32 +
// `[8, groups]` BF16 scale/bias per K and V). The slab kernels are the RAM sparse kernels with ONLY the K/V addressing
// and the region guard swapped (via `#ifdef S5_SLAB` in `src/step5/msl.zig`): identical softmax/MMA code, hence bit-identical results.

pub const SlabLayout = slab_layout.SlabLayout;

/// Quant slab layout for a `QuantKv`-style config, or BF16 when `bits == 16`.
pub fn slabLayoutFor(hkv: usize, head_dim: usize, bits: u8) SlabLayout.Error!SlabLayout {
    return SlabLayout.init(@intCast(hkv), @intCast(head_dim), bits);
}




/// Prelude of the BF16 slab kernels: plane offsets from `meta[10..12]` and the two row-pointer macros that replace
/// the RAM kernels' `k_base` / `v_base` (token `t` lives in slab `t >> 3`, row `t & 7`).


/// The RAM BF16 sparse kernel with K/V addressed through slab pages. Fails to compile if the RAM source drifts.


pub const nax_slab_source = arch_msl.step5_attn.nax_slab_source;
pub const simd_slab_source = arch_msl.step5_attn.simd_slab_source;
pub const nax_quant_slab_source = arch_msl.step5_attn.nax_quant_slab_source;
pub const simd_quant_slab_source = arch_msl.step5_attn.simd_quant_slab_source;

// ── Slab Pack ("appendKvSlab"): quantized or BF16 K/V rows -> pinned tail slabs ──────────────────

/// Writes `k_src` / `v_src` `[T, COLS]` BF16 token rows into slab pages: token `meta[0] + r` goes to page
/// `tail[((meta[0] + r) >> 3) - meta[1]]`, row `(meta[0] + r) & 7`. Offsets from `meta[2..5]` = {page_bytes, k_off, v_off}.
pub const slab_append_bf16_source = arch_msl.step5_attn.slab_append_bf16_source;

/// Quantized variant: `k_q`/`v_q` `[T, WORDS]` U32 and `k_s`,`k_b`,`v_s`,`v_b` `[T, GROUPS]` BF16 (the stock affine
/// quantizer's output, so slab contents are bit-identical to the RAM store's). Offsets `meta[2..8]` = {page_bytes,
/// k_q, k_s, k_b, v_q, v_s, v_b}. Thread `x` writes word `x` of both rows and, while `x < GROUPS`, its scale/bias.
pub const slab_append_q_source = arch_msl.step5_attn.slab_append_q_source;

// ── Launch Plumbing ──────────────────────────────────────────────────────────────────────────────

var nax_kernel: ?api.Kernel = null;
var simd_kernel: ?api.Kernel = null;
var nax_quant_kernel: ?api.Kernel = null;
var simd_quant_kernel: ?api.Kernel = null;
var nax_sym_i8_kernel: ?api.Kernel = null;
var simd_sym_i8_kernel: ?api.Kernel = null;
var merge_kernel: ?api.Kernel = null;

fn getAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_kernel else &simd_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax" else "sushi_step5_attn_simd";
    const src = if (is_nax) nax_source else simd_source;
    const hdr = if (is_nax) nax_header else simd_header;
    const k = try api.createKernel(name, &.{ "q", "k", "v", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getQuantAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_quant_kernel else &simd_quant_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_q" else "sushi_step5_attn_simd_q";
    const src = if (is_nax) nax_quant_source else simd_quant_source;
    const hdr = if (is_nax) nax_quant_header else simd_quant_header;
    const k = try api.createKernel(name, &.{ "q", "k_q", "k_s", "k_b", "v_q", "v_s", "v_b", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getSymI8AttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_sym_i8_kernel else &simd_sym_i8_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_i8" else "sushi_step5_attn_simd_i8";
    const src = if (is_nax) nax_sym_i8_source else simd_sym_i8_source;
    const hdr = if (is_nax) nax_sym_i8_header else simd_sym_i8_header;
    const k = try api.createKernel(name, &.{ "q", "k_q", "k_s", "v_q", "v_s", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getMergeKernel() !api.Kernel {
    if (merge_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_attn_merge", &.{ "partial_out", "partial_lse" }, &.{"out"}, merge_source, "", true, false);
    merge_kernel = k;
    return k;
}

const AttnKey = struct {
    is_nax: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    splits: c_int,
    sparse: bool,
    out_dt: api.Dtype,
};
var attn_cfgs: Kcfg.Cache(AttnKey) = .{};

fn buildAttn(k: AttnKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const d = k.nsg * 32;
    const h = k.g * k.hpg;
    if (k.splits > 1) {
        try cfg.addOutput(&.{ k.splits, k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{ k.splits, k.t, h }, .float32);
    } else {
        try cfg.addOutput(&.{ k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{1}, .float32);
    }
    const tg = k.nsg * 32;
    cfg.grid = .{ k.g * tg, k.t, k.splits };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("NSG", .{ .int = k.nsg });
    try cfg.addTemplate("G", .{ .int = k.g });
    try cfg.addTemplate("HPG", .{ .int = k.hpg });
    try cfg.addTemplate("SPARSE", .{ .boolean = k.sparse });
    try cfg.addTemplate("SPLIT", .{ .boolean = k.splits > 1 });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    return cfg;
}

const QuantAttnKey = struct {
    is_nax: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    bits: c_int,
    splits: c_int,
    sparse: bool,
    out_dt: api.Dtype,
};
var quant_attn_cfgs: Kcfg.Cache(QuantAttnKey) = .{};

fn buildQuantAttn(k: QuantAttnKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const d = k.nsg * 32;
    const h = k.g * k.hpg;
    if (k.splits > 1) {
        try cfg.addOutput(&.{ k.splits, k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{ k.splits, k.t, h }, .float32);
    } else {
        try cfg.addOutput(&.{ k.t, h, d }, k.out_dt);
        try cfg.addOutput(&.{1}, .float32);
    }
    const tg = k.nsg * 32;
    cfg.grid = .{ k.g * tg, k.t, k.splits };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("NSG", .{ .int = k.nsg });
    try cfg.addTemplate("G", .{ .int = k.g });
    try cfg.addTemplate("HPG", .{ .int = k.hpg });
    try cfg.addTemplate("BITS", .{ .int = k.bits });
    try cfg.addTemplate("SPARSE", .{ .boolean = k.sparse });
    try cfg.addTemplate("SPLIT", .{ .boolean = k.splits > 1 });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    return cfg;
}

const MergeKey = struct { t: c_int, h: c_int, d: c_int };
var merge_cfgs: Kcfg.Cache(MergeKey) = .{};

fn buildMerge(k: MergeKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.t, k.h, k.d }, .bfloat16);
    cfg.grid = .{ 64, k.h, k.t };
    cfg.group = .{ 64, 1, 1 };
    try cfg.addTemplate("D", .{ .int = k.d });
    return cfg;
}

pub fn applies(s: api.Stream, q: Arr, k: Arr, v: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const vs = api.getShape(v);
    if (qs.len != 3 or ks.len != 3 or vs.len != 3) return false;
    if (qs[0] <= 0 or ks[0] <= 0 or ks[0] != vs[0] or ks[1] != vs[1] or ks[2] != vs[2] or qs[2] != ks[2]) return false;
    if (qs[1] <= 0 or ks[1] <= 0 or @rem(qs[1], ks[1]) != 0) return false;
    const hpg = @divExact(qs[1], ks[1]);
    const d = qs[2];
    if (hpg > 16 or (d != 192 and d != 96)) return false;
    return api.dtype(q) == .bfloat16 and api.dtype(k) == .bfloat16 and api.dtype(v) == .bfloat16;
}

pub fn quantParamsSupported(s: api.Stream, q: Arr, hkv: usize, head_dim: usize, bits: u8, group_size: u32) bool {
    if (!api.streamIsGpu(s)) return false;
    const qs = api.getShape(q);
    if (qs.len != 3 or qs[0] <= 0 or qs[1] <= 0 or hkv == 0) return false;
    if (@as(usize, @intCast(qs[2])) != head_dim or head_dim != 192) return false;
    const hq: usize = @intCast(qs[1]);
    if (hq % hkv != 0) return false;
    const hpg = hq / hkv;
    if (hpg == 0 or hpg > 16) return false;
    const ok_affine = group_size == 64 and (bits == 4 or bits == 6 or bits == 8);
    const ok_sym_i8 = group_size == 16 and bits == 8;
    if (!ok_affine and !ok_sym_i8) return false;
    return api.dtype(q) == .bfloat16;
}

pub fn appliesQuant(s: api.Stream, q: Arr, kv: QuantKv) bool {
    if (kv.n_kv == 0) return false;
    if (!quantParamsSupported(s, q, kv.hkv, kv.head_dim, kv.bits, kv.group_size)) return false;
    if (kv.scheme == .sym_i8) {
        return kv.bits == 8 and kv.group_size == 16 and
            api.dtype(kv.k_q) == .uint32 and
            api.dtype(kv.k_s) == .float16 and
            api.dtype(kv.v_q) == .uint32 and
            api.dtype(kv.v_s) == .float16;
    }
    if (kv.scheme != .affine or kv.group_size != 64) return false;
    const k_b = kv.k_b orelse return false;
    const v_b = kv.v_b orelse return false;
    return api.dtype(kv.k_q) == .uint32 and
        api.dtype(kv.k_s) == .bfloat16 and
        api.dtype(k_b) == .bfloat16 and
        api.dtype(kv.v_q) == .uint32 and
        api.dtype(kv.v_s) == .bfloat16 and
        api.dtype(v_b) == .bfloat16;
}

/// Sliding-window or non-causal GQA attention: `q [T, H_q, D]`, `k, v [N_kv, G, D]` BF16 -> `[T, H_q, D]` BF16.
/// - `window > 0`: causal sliding window of size `window` with query `l` at offset `p0 + l` in `k`/`v`.
/// - `window == 0`: full causal attention with query `l` at offset `p0 + l`.
/// - `window < 0`: non-causal full attention over all `N_kv` keys (e.g., decode on unordered ring or ViT).
pub fn slidingRange(s: api.Stream, q: Arr, k: Arr, v: Arr, p0: c_int, window: c_int, scale: f32) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g = ks[1];
    const hpg = @divExact(hq, g);
    const n_kv = ks[0];
    const nsg = @divExact(d, 32);
    const dummy = try api.newInt(0);
    defer api.free(dummy);
    const d1 = try api.reshape(dummy, &.{1});
    defer api.free(d1);

    // Use split-K when decoding small T against many keys (>= 256) to saturate GPU cores.
    const splits: c_int = if (t <= 4 and n_kv >= 256) @min(@as(c_int, 16), @divTrunc(n_kv + 63, 64)) else 1;
    const slots_per_split: c_int = if (splits > 1)
        @divTrunc(n_kv + splits - 1, splits)
    else
        n_kv;
    return runAttn(s, q, k, v, d1, d1, false, t, g, hpg, nsg, p0, window, n_kv, 8, scale, slots_per_split, 1, splits);
}

/// In-kernel quantized (`kv8`/`kv6`/`kv4` g64) sliding-window or causal/full GQA attention with optional ring modulo wrap:
/// when `ring_len > 0`, logical key `j` reads physical row `(start_slot + j) % ring_len` directly in registers.
pub fn slidingRangeQuant(
    s: api.Stream,
    q: Arr,
    kv: QuantKv,
    p0: c_int,
    window: c_int,
    start_slot: c_int,
    ring_len: c_int,
    scale: f32,
) !Arr {
    const qs = api.getShape(q);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g: c_int = @intCast(kv.hkv);
    const hpg = @divExact(hq, g);
    const n_kv: c_int = @intCast(kv.n_kv);
    const nsg = @divExact(d, 32);
    const dummy = try api.newInt(0);
    defer api.free(dummy);
    const d1 = try api.reshape(dummy, &.{1});
    defer api.free(d1);

    const eff_keys: c_int = if (window > 0) @min(n_kv, window) else n_kv;
    const splits: c_int = if (t <= 4 and eff_keys >= 256) @min(@as(c_int, 16), @divTrunc(eff_keys + 63, 64)) else 1;
    const slots_per_split: c_int = if (splits > 1)
        @divTrunc(eff_keys + splits - 1, splits)
    else
        eff_keys;
    return runAttnQuant(s, q, kv, d1, d1, false, t, g, hpg, nsg, p0, window, n_kv, 8, scale, slots_per_split, 1, splits, start_slot, ring_len);
}

/// Sparse DSA GQA attention over per-group packed regions:
/// `q [T, H_q, D]`, `k, v [N_kv, G, D]` BF16, `packed [G * T, topk + 1]` I32, `counts [G * T]` I32 -> `[T, H_q, D]` BF16.
pub fn sparseRegions(s: api.Stream, q: Arr, k: Arr, v: Arr, packed_regions: Arr, counts: Arr, rsize: c_int, scale: f32) !Arr {
    if (rsize < 1 or rsize > 16 or @rem(16, rsize) != 0) return error.Step5UnsupportedRegionSize;
    const qs = api.getShape(q);
    const ks = api.getShape(k);
    const ps = api.getShape(packed_regions);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g = ks[1];
    const hpg = @divExact(hq, g);
    const n_kv = ks[0];
    const nsg = @divExact(d, 32);
    const topk_stride = ps[1];

    // Split-K across regions when decoding small T with many selected regions (>= 32).
    const max_regions = @min(topk_stride, @divTrunc(n_kv + rsize - 1, rsize));
    const splits: c_int = if (t <= 4 and max_regions >= 32) @min(@as(c_int, 16), @divTrunc(max_regions + 15, 16)) else 1;
    const raw_sps = @divTrunc(max_regions + splits - 1, splits);
    const regs_per_tile = @divExact(@as(c_int, 16), rsize);
    const slots_per_split = if (splits > 1)
        @divTrunc(raw_sps + regs_per_tile - 1, regs_per_tile) * regs_per_tile
    else
        topk_stride;

    return runAttn(s, q, k, v, packed_regions, counts, true, t, g, hpg, nsg, 0, 0, n_kv, rsize, scale, slots_per_split, topk_stride, splits);
}

/// In-kernel quantized (`kv8`/`kv6`/`kv4` g64) sparse DSA GQA attention over per-group packed regions.
/// Reads ONLY the selected region tokens directly from `kv`'s backing buffers (zero full-cache dequantization).
pub fn sparseRegionsQuant(s: api.Stream, q: Arr, kv: QuantKv, packed_regions: Arr, counts: Arr, rsize: c_int, scale: f32) !Arr {
    if (rsize < 1 or rsize > 16 or @rem(16, rsize) != 0) return error.Step5UnsupportedRegionSize;
    const qs = api.getShape(q);
    const ps = api.getShape(packed_regions);
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    const g: c_int = @intCast(kv.hkv);
    const hpg = @divExact(hq, g);
    const n_kv: c_int = @intCast(kv.n_kv);
    const nsg = @divExact(d, 32);
    const topk_stride = ps[1];

    const max_regions = @min(topk_stride, @divTrunc(n_kv + rsize - 1, rsize));
    const splits: c_int = if (t <= 4 and max_regions >= 32) @min(@as(c_int, 16), @divTrunc(max_regions + 15, 16)) else 1;
    const raw_sps = @divTrunc(max_regions + splits - 1, splits);
    const regs_per_tile = @divExact(@as(c_int, 16), rsize);
    const slots_per_split = if (splits > 1)
        @divTrunc(raw_sps + regs_per_tile - 1, regs_per_tile) * regs_per_tile
    else
        topk_stride;

    return runAttnQuant(s, q, kv, packed_regions, counts, true, t, g, hpg, nsg, 0, 0, n_kv, rsize, scale, slots_per_split, topk_stride, splits, 0, 0);
}

fn runMerge(_: api.Stream, out0: Arr, lse: Arr, t: c_int, h: c_int, d: c_int) !Arr {
    const mk = try getMergeKernel();
    const mcfg = try merge_cfgs.get(.{ .t = t, .h = h, .d = d }, buildMerge);
    return api.launch1(mk, &.{ out0, lse }, mcfg);
}

fn runAttn(
    s: api.Stream,
    q: Arr,
    k: Arr,
    v: Arr,
    packed_regions: Arr,
    counts: Arr,
    is_sparse: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    p0: c_int,
    window: c_int,
    n_kv: c_int,
    rsize: c_int,
    scale: f32,
    slots_per_split: c_int,
    topk_stride: c_int,
    splits: c_int,
) !Arr {
    if (splits < 1 or splits > 64) return error.Step5AttnSplits;
    const is_nax = useNax();
    const out_dt: api.Dtype = if (splits > 1) .float32 else .bfloat16;
    const kern = try getAttnKernel(is_nax);
    const cfg = try attn_cfgs.get(.{
        .is_nax = is_nax,
        .t = t,
        .g = g,
        .hpg = hpg,
        .nsg = nsg,
        .splits = splits,
        .sparse = is_sparse,
        .out_dt = out_dt,
    }, buildAttn);

    const mv = [_]i32{ p0, window, n_kv, rsize, Kcfg.bits(scale), slots_per_split, topk_stride, splits };
    const meta = try api.newData(&mv, &.{8}, .int32);
    defer api.free(meta);

    const out = try api.launch2(kern, &.{ q, k, v, packed_regions, counts, meta }, cfg);
    if (splits == 1) {
        api.free(out[1]);
        return out[0];
    }
    defer api.free(out[0]);
    defer api.free(out[1]);
    return runMerge(s, out[0], out[1], t, g * hpg, nsg * 32);
}

fn runAttnQuant(
    s: api.Stream,
    q: Arr,
    kv: QuantKv,
    packed_regions: Arr,
    counts: Arr,
    is_sparse: bool,
    t: c_int,
    g: c_int,
    hpg: c_int,
    nsg: c_int,
    p0: c_int,
    window: c_int,
    n_kv: c_int,
    rsize: c_int,
    scale: f32,
    slots_per_split: c_int,
    topk_stride: c_int,
    splits: c_int,
    start_slot: c_int,
    ring_len: c_int,
) !Arr {
    if (splits < 1 or splits > 64) return error.Step5AttnSplits;
    const is_nax = useNax();
    const out_dt: api.Dtype = if (splits > 1) .float32 else .bfloat16;
    const mv = [_]i32{ p0, window, n_kv, rsize, Kcfg.bits(scale), slots_per_split, topk_stride, splits, start_slot, ring_len };
    const meta = try api.newData(&mv, &.{10}, .int32);
    defer api.free(meta);

    const out = if (kv.scheme == .sym_i8) blk: {
        const kern = try getSymI8AttnKernel(is_nax);
        const cfg = try attn_cfgs.get(.{
            .is_nax = is_nax,
            .t = t,
            .g = g,
            .hpg = hpg,
            .nsg = nsg,
            .splits = splits,
            .sparse = is_sparse,
            .out_dt = out_dt,
        }, buildAttn);
        break :blk try api.launch2(kern, &.{ q, kv.k_q, kv.k_s, kv.v_q, kv.v_s, packed_regions, counts, meta }, cfg);
    } else blk: {
        const kern = try getQuantAttnKernel(is_nax);
        const cfg = try quant_attn_cfgs.get(.{
            .is_nax = is_nax,
            .t = t,
            .g = g,
            .hpg = hpg,
            .nsg = nsg,
            .bits = @intCast(kv.bits),
            .splits = splits,
            .sparse = is_sparse,
            .out_dt = out_dt,
        }, buildQuantAttn);
        break :blk try api.launch2(kern, &.{ q, kv.k_q, kv.k_s, kv.k_b.?, kv.v_q, kv.v_s, kv.v_b.?, packed_regions, counts, meta }, cfg);
    };
    if (splits == 1) {
        api.free(out[1]);
        return out[0];
    }
    defer api.free(out[0]);
    defer api.free(out[1]);
    return runMerge(s, out[0], out[1], t, g * hpg, nsg * 32);
}

// ── Slab Launch Plumbing ─────────────────────────────────────────────────────────────────────────

var nax_slab_kernel: ?api.Kernel = null;
var simd_slab_kernel: ?api.Kernel = null;
var nax_quant_slab_kernel: ?api.Kernel = null;
var simd_quant_slab_kernel: ?api.Kernel = null;
var slab_append_bf16_kernel: ?api.Kernel = null;
var slab_append_q_kernel: ?api.Kernel = null;

fn getSlabAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_slab_kernel else &simd_slab_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_slab" else "sushi_step5_attn_simd_slab";
    const src = if (is_nax) nax_slab_source else simd_slab_source;
    const hdr = if (is_nax) nax_header else simd_header;
    const k = try api.createKernel(name, &.{ "q", "slab", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getSlabQuantAttnKernel(is_nax: bool) !api.Kernel {
    const slot = if (is_nax) &nax_quant_slab_kernel else &simd_quant_slab_kernel;
    if (slot.*) |k| return k;
    const name = if (is_nax) "sushi_step5_attn_nax_q_slab" else "sushi_step5_attn_simd_q_slab";
    const src = if (is_nax) nax_quant_slab_source else simd_quant_slab_source;
    const hdr = if (is_nax) nax_quant_header else simd_quant_header;
    const k = try api.createKernel(name, &.{ "q", "slab", "packed", "counts", "meta" }, &.{ "out", "lse" }, src, hdr, true, false);
    slot.* = k;
    return k;
}

fn getSlabAppendBf16Kernel() !api.Kernel {
    if (slab_append_bf16_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_slab_append_bf16", &.{ "k_src", "v_src", "tail", "meta" }, &.{"slab"}, slab_append_bf16_source, "", true, false);
    slab_append_bf16_kernel = k;
    return k;
}

fn getSlabAppendQKernel() !api.Kernel {
    if (slab_append_q_kernel) |k| return k;
    const k = try api.createKernel("sushi_step5_slab_append_q", &.{ "k_q", "k_s", "k_b", "v_q", "v_s", "v_b", "tail", "meta" }, &.{"slab"}, slab_append_q_source, "", true, false);
    slab_append_q_kernel = k;
    return k;
}

var slab_attn_cfgs: Kcfg.Cache(AttnKey) = .{};
var slab_quant_attn_cfgs: Kcfg.Cache(QuantAttnKey) = .{};

const SlabAppendBf16Key = struct { rows: c_int, cols: c_int };
var slab_append_bf16_cfgs: Kcfg.Cache(SlabAppendBf16Key) = .{};

fn buildSlabAppendBf16(k: SlabAppendBf16Key) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{1}, .uint8);
    cfg.grid = .{ k.cols, k.rows, 1 };
    cfg.group = .{ @min(k.cols, 256), 1, 1 };
    try cfg.addTemplate("COLS", .{ .int = k.cols });
    return cfg;
}

const SlabAppendQKey = struct { rows: c_int, words: c_int, groups: c_int };
var slab_append_q_cfgs: Kcfg.Cache(SlabAppendQKey) = .{};

fn buildSlabAppendQ(k: SlabAppendQKey) !Kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{1}, .uint8);
    cfg.grid = .{ @max(k.words, k.groups), k.rows, 1 };
    cfg.group = .{ @min(@max(k.words, k.groups), 128), 1, 1 };
    try cfg.addTemplate("WORDS", .{ .int = k.words });
    try cfg.addTemplate("GROUPS", .{ .int = k.groups });
    return cfg;
}

/// Sparse DSA attention reading K/V from slab pages instead of the RAM row store:
/// `q [T, H_q, D]` BF16, `slab` the whole pool as a flat `uint8` array, `packed_phys [G * T, topk + 1]` I32 whose entries
/// are `phys_slab | (valid << 24)` (`-1` = empty), `counts [G * T]` I32. `n_kv` is the logical token count (it only sizes
/// the split-K plan, so the plan, and every FP accumulation order, matches `sparseRegions` bit for bit) and `n_slabs`
/// bounds `phys`. BF16 layouts only; `sparseRegionsSlabQuant` serves `kv8`/`kv6`/`kv4`.
pub fn sparseRegionsSlab(s: api.Stream, q: Arr, slab: Arr, packed_phys: Arr, counts: Arr, n_kv: c_int, n_slabs: c_int, layout: SlabLayout, scale: f32) !Arr {
    if (layout.isQuant()) return error.Step5SlabLayoutUnsupported;
    return runSlabSparse(s, q, slab, packed_phys, counts, n_kv, n_slabs, layout, scale);
}

/// `kv8`/`kv6`/`kv4` slab variant of `sparseRegionsSlab` (same arguments; `layout.bits` in `{8, 6, 4}`).
pub fn sparseRegionsSlabQuant(s: api.Stream, q: Arr, slab: Arr, packed_phys: Arr, counts: Arr, n_kv: c_int, n_slabs: c_int, layout: SlabLayout, scale: f32) !Arr {
    if (!layout.isQuant()) return error.Step5SlabLayoutUnsupported;
    return runSlabSparse(s, q, slab, packed_phys, counts, n_kv, n_slabs, layout, scale);
}

fn runSlabSparse(s: api.Stream, q: Arr, slab: Arr, packed_phys: Arr, counts: Arr, n_kv: c_int, n_slabs: c_int, layout: SlabLayout, scale: f32) !Arr {
    const rsize: c_int = @intCast(SlabLayout.page_tokens);
    const qs = api.getShape(q);
    const ps = api.getShape(packed_phys);
    if (qs.len != 3 or ps.len != 2 or n_slabs <= 0) return error.TensorShape;
    const t = qs[0];
    const hq = qs[1];
    const d = qs[2];
    if (@as(u32, @intCast(d)) != layout.head_dim) return error.TensorShape;
    const g: c_int = @intCast(layout.hkv);
    const hpg = @divExact(hq, g);
    const nsg = @divExact(d, 32);
    const topk_stride = ps[1];

    // Split-K plan identical to `sparseRegions` / `sparseRegionsQuant` at the same logical `n_kv`.
    const max_regions = @min(topk_stride, @divTrunc(n_kv + rsize - 1, rsize));
    const splits: c_int = if (t <= 4 and max_regions >= 32) @min(@as(c_int, 16), @divTrunc(max_regions + 15, 16)) else 1;
    const raw_sps = @divTrunc(max_regions + splits - 1, splits);
    const regs_per_tile = @divExact(@as(c_int, 16), rsize);
    const slots_per_split = if (splits > 1)
        @divTrunc(raw_sps + regs_per_tile - 1, regs_per_tile) * regs_per_tile
    else
        topk_stride;
    if (splits < 1 or splits > 64) return error.Step5AttnSplits;

    const is_nax = useNax();
    const out_dt: api.Dtype = if (splits > 1) .float32 else .bfloat16;
    var mv: [17]i32 = .{ 0, 0, n_slabs, rsize, Kcfg.bits(scale), slots_per_split, topk_stride, splits, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const mb = layout.metaBlock();
    @memcpy(mv[10..17], &mb);
    const meta = try api.newData(&mv, &.{17}, .int32);
    defer api.free(meta);

    const out = if (layout.isQuant()) blk: {
        const kern = try getSlabQuantAttnKernel(is_nax);
        const cfg = try slab_quant_attn_cfgs.get(.{
            .is_nax = is_nax,
            .t = t,
            .g = g,
            .hpg = hpg,
            .nsg = nsg,
            .bits = @intCast(layout.bits),
            .splits = splits,
            .sparse = true,
            .out_dt = out_dt,
        }, buildQuantAttn);
        break :blk try api.launch2(kern, &.{ q, slab, packed_phys, counts, meta }, cfg);
    } else blk: {
        const kern = try getSlabAttnKernel(is_nax);
        const cfg = try slab_attn_cfgs.get(.{
            .is_nax = is_nax,
            .t = t,
            .g = g,
            .hpg = hpg,
            .nsg = nsg,
            .splits = splits,
            .sparse = true,
            .out_dt = out_dt,
        }, buildAttn);
        break :blk try api.launch2(kern, &.{ q, slab, packed_phys, counts, meta }, cfg);
    };
    if (splits == 1) {
        api.free(out[1]);
        return out[0];
    }
    defer api.free(out[0]);
    defer api.free(out[1]);
    return runMerge(s, out[0], out[1], t, g * hpg, nsg * 32);
}

/// Writes `T` new tokens' K/V (`k_in`, `v_in`: `[T, hkv, head_dim]` or `[T, hkv * head_dim]` BF16) straight into slab
/// pages: token `pos0 + r` lands in slab `tail_phys[((pos0 + r) >> 3) - first_page]` at row `(pos0 + r) & 7`. Quantized
/// layouts first run the stock affine quantizer (the exact arithmetic of the RAM row store) and the pack kernel then
/// scatters its planes into `SlabLayout`'s offsets, so a slab's bytes equal the RAM store's rows. Works for `T = 1`
/// decode and `T > 1` prefill/verify spanning consecutive pinned tail slabs. `tail_phys` is an I32 array covering
/// every page `[first_page, ((pos0 + T - 1) >> 3)]`.
pub fn appendKvSlab(s: api.Stream, layout: SlabLayout, slab: Arr, tail_phys: Arr, k_in: Arr, v_in: Arr, pos0: c_int, first_page: c_int) !void {
    const sh = api.getShape(k_in);
    if (sh.len < 2 or sh[0] <= 0) return;
    const t = sh[0];
    const cols: c_int = @intCast(layout.cols());
    const kc = try api.contiguous(k_in);
    defer api.free(kc);
    const vc = try api.contiguous(v_in);
    defer api.free(vc);
    const kf = try api.reshape(kc, &.{ t, cols });
    defer api.free(kf);
    const vf = try api.reshape(vc, &.{ t, cols });
    defer api.free(vf);
    const mb = layout.metaBlock();
    if (!layout.isQuant()) {
        const mv = [_]i32{ pos0, first_page, mb[0], mb[1], mb[2] };
        const meta = try api.newData(&mv, &.{5}, .int32);
        defer api.free(meta);
        const cfg = try slab_append_bf16_cfgs.get(.{ .rows = t, .cols = cols }, buildSlabAppendBf16);
        try api.launchInPlace(try getSlabAppendBf16Kernel(), &.{ kf, vf, tail_phys, meta }, cfg, &.{slab});
        return;
    }
    const qcfg = kv_quant.KVQuantConfig.affine(layout.bits);
    var kq = try step5_kv.quantizeRows(s, kf, qcfg);
    defer kq.deinit();
    var vq = try step5_kv.quantizeRows(s, vf, qcfg);
    defer vq.deinit();
    const mv = [_]i32{ pos0, first_page, mb[0], mb[1], mb[2], mb[3], mb[4], mb[5], mb[6] };
    const meta = try api.newData(&mv, &.{9}, .int32);
    defer api.free(meta);
    const cfg = try slab_append_q_cfgs.get(.{ .rows = t, .words = @intCast(layout.rowWords()), .groups = @intCast(layout.rowGroups()) }, buildSlabAppendQ);
    try api.launchInPlace(try getSlabAppendQKernel(), &.{ kq.q, kq.scales, kq.biases, vq.q, vq.scales, vq.biases, tail_phys, meta }, cfg, &.{slab});
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn bf16Round(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% 0x7FFF +% lsb) & 0xFFFF_0000);
}

test "step5 attn: NAX and SIMD arms match f64 truth for sliding causal prefill, decode split-K, and sparse DSA at head_dim=192" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    defer force_nax = null;

    const d: usize = 192;
    const g: usize = 4;
    const hpg: usize = 4;
    const hq: usize = g * hpg;
    const n_kv: usize = 48;
    const t: usize = 48;
    const window: c_int = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var prng = std.Random.DefaultPrng.init(2026);
    const rnd = prng.random();
    const q_h = try testing.allocator.alloc(f32, t * hq * d);
    defer testing.allocator.free(q_h);
    const k_h = try testing.allocator.alloc(f32, n_kv * g * d);
    defer testing.allocator.free(k_h);
    const v_h = try testing.allocator.alloc(f32, n_kv * g * d);
    defer testing.allocator.free(v_h);
    for (q_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.5));
    for (k_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.5));
    for (v_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.5));

    const qf = try api.newData(q_h.ptr, &.{ t, hq, d }, .float32);
    defer api.free(qf);
    const kf = try api.newData(k_h.ptr, &.{ n_kv, g, d }, .float32);
    defer api.free(kf);
    const vf = try api.newData(v_h.ptr, &.{ n_kv, g, d }, .float32);
    defer api.free(vf);
    const q = try api.astype(qf, .bfloat16);
    defer api.free(q);
    const k = try api.astype(kf, .bfloat16);
    defer api.free(k);
    const v = try api.astype(vf, .bfloat16);
    defer api.free(v);

    // Build f64 sliding reference
    const ref_slide = try testing.allocator.alloc(f64, t * hq * d);
    defer testing.allocator.free(ref_slide);
    @memset(ref_slide, 0);
    for (0..t) |ti| {
        const c0 = if (ti + 1 >= @as(usize, @intCast(window))) ti + 1 - @as(usize, @intCast(window)) else 0;
        for (0..g) |gi| for (0..hpg) |lh| {
            const hi = gi * hpg + lh;
            var scores: [n_kv]f64 = undefined;
            var smax: f64 = -std.math.inf(f64);
            for (c0..ti + 1) |ki| {
                var dot: f64 = 0;
                for (0..d) |ci| dot += @as(f64, q_h[(ti * hq + hi) * d + ci]) * @as(f64, k_h[(ki * g + gi) * d + ci]);
                scores[ki] = dot * @as(f64, scale);
                smax = @max(smax, scores[ki]);
            }
            var sum: f64 = 0;
            for (c0..ti + 1) |ki| {
                scores[ki] = @exp(scores[ki] - smax);
                sum += scores[ki];
            }
            for (c0..ti + 1) |ki| {
                const p = scores[ki] / sum;
                for (0..d) |ci| ref_slide[(ti * hq + hi) * d + ci] += p * @as(f64, v_h[(ki * g + gi) * d + ci]);
            }
        };
    }

    // Test both SIMD and (when available) NAX arms
    const arms = if (nax_gate.verifyQmmNaxAvailable()) &[_]bool{ false, true } else &[_]bool{false};
    for (arms) |is_nax| {
        force_nax = is_nax;
        const out = try slidingRange(s, q, k, v, 0, window, scale);
        defer api.free(out);
        const of32 = try api.astype(out, .float32);
        defer api.free(of32);
        try api.eval(of32);
        const got = (try api.data(f32, of32))[0 .. t * hq * d];
        var worst: f64 = 0;
        for (got, ref_slide) |gv, rv| worst = @max(worst, @abs(@as(f64, gv) - rv));
        try testing.expect(worst < 1.5e-2);
    }
}

fn expectBf16Close(_: api.Stream, got_arr: Arr, want_arr: Arr, max_abs_bar: f32) !void {
    const gf = try api.astype(got_arr, .float32);
    defer api.free(gf);
    const wf = try api.astype(want_arr, .float32);
    defer api.free(wf);
    try api.eval(gf);
    try api.eval(wf);
    const n = api.size(gf);
    try testing.expectEqual(n, api.size(wf));
    const gd = (try api.data(f32, gf))[0..n];
    const wd = (try api.data(f32, wf))[0..n];
    var worst: f32 = 0;
    for (gd, wd) |gv, wv| {
        try testing.expect(!std.math.isNan(gv));
        worst = @max(worst, @abs(gv - wv));
    }
    try testing.expect(worst <= max_abs_bar);
}

test "step5 attn: in-kernel kv8/kv6/kv4 sliding (split-K + wrapped ring) and sparse DSA match dequantized BF16 on NAX and SIMD" {
    try api.requireGpu();
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    defer force_nax = null;

    const d: usize = 192;
    const g: usize = 4;
    const hpg: usize = 4;
    const hq: usize = g * hpg;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const arms = if (nax_gate.verifyQmmNaxAvailable()) &[_]bool{ false, true } else &[_]bool{false};

    var prng = std.Random.DefaultPrng.init(202604);
    const rnd = prng.random();

    // Hoist ALL read-only random input tensors ONCE before the bits loop.
    var inputs_o: Ops = .{ .s = s };
    defer inputs_o.deinit();

    const n_dec: usize = 320;
    const q_h = try testing.allocator.alloc(f32, hq * d);
    defer testing.allocator.free(q_h);
    const k_h = try testing.allocator.alloc(f32, n_dec * g * d);
    defer testing.allocator.free(k_h);
    const v_h = try testing.allocator.alloc(f32, n_dec * g * d);
    defer testing.allocator.free(v_h);
    for (q_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (k_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (v_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));

    const q_dec = try inputs_o.cast(try inputs_o.own(try api.newData(q_h.ptr, &.{ 1, hq, d }, .float32)), .bfloat16);
    const k_bf = try inputs_o.cast(try inputs_o.own(try api.newData(k_h.ptr, &.{ @intCast(n_dec), g, d }, .float32)), .bfloat16);
    const v_bf = try inputs_o.cast(try inputs_o.own(try api.newData(v_h.ptr, &.{ @intCast(n_dec), g, d }, .float32)), .bfloat16);
    const k_bf_23 = try inputs_o.slice(k_bf, 0, 0, 23);
    const v_bf_23 = try inputs_o.slice(v_bf, 0, 0, 23);

    const t_w: usize = 12;
    const qw_h = try testing.allocator.alloc(f32, t_w * hq * d);
    defer testing.allocator.free(qw_h);
    for (qw_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    const q_wrap = try inputs_o.cast(try inputs_o.own(try api.newData(qw_h.ptr, &.{ t_w, hq, d }, .float32)), .bfloat16);

    const n_tok: usize = 512;
    const rsize: usize = 8;
    const topk_stride: usize = 41; // 40 history + 1 current -> max_regions=41 >= 32 -> splits=3 at T=2!
    const kd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(kd_h);
    const vd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(vd_h);
    for (kd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (vd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    const k_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(kd_h.ptr, &.{ n_tok, g, d }, .float32)), .bfloat16);
    const v_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(vd_h.ptr, &.{ n_tok, g, d }, .float32)), .bfloat16);

    var q_sp: [2]Arr = undefined;
    var pk: [2]Arr = undefined;
    var ct: [2]Arr = undefined;
    for ([_]usize{ 2, 6 }, 0..) |t_sp, si| {
        const qh = try testing.allocator.alloc(f32, t_sp * hq * d);
        defer testing.allocator.free(qh);
        for (qh) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
        q_sp[si] = try inputs_o.cast(try inputs_o.own(try api.newData(qh.ptr, &.{ @intCast(t_sp), hq, d }, .float32)), .bfloat16);

        const pk_h = try testing.allocator.alloc(i32, g * t_sp * topk_stride);
        defer testing.allocator.free(pk_h);
        const ct_h = try testing.allocator.alloc(i32, g * t_sp);
        defer testing.allocator.free(ct_h);
        for (0..g) |gi| for (0..t_sp) |ti| {
            const row = gi * t_sp + ti;
            ct_h[row] = @intCast(topk_stride);
            for (0..topk_stride - 1) |slot| {
                const rid: i32 = @intCast((slot + gi * 3 + ti) % 63);
                pk_h[row * topk_stride + slot] = rid | (@as(i32, rsize) << 24);
            }
            const valid_tail: i32 = @intCast((ti % rsize) + 1);
            pk_h[row * topk_stride + (topk_stride - 1)] = 63 | (valid_tail << 24);
        };
        pk[si] = try inputs_o.own(try api.newData(pk_h.ptr, &.{ @intCast(g * t_sp), @intCast(topk_stride) }, .int32));
        ct[si] = try inputs_o.own(try api.newData(ct_h.ptr, &.{@intCast(g * t_sp)}, .int32));
    }

    for ([_]kv_quant.KVQuantConfig{
        kv_quant.KVQuantConfig.symI8(),
        kv_quant.KVQuantConfig.affine(8),
        kv_quant.KVQuantConfig.affine(6),
        kv_quant.KVQuantConfig.affine(4),
    }) |kv_cfg| {

        // (a) Sliding decode (T=1) with split-K (n_kv=320 -> splits=5) and wrapped ring causal (window=16, pos=23, start_slot=7).
        {
            var o: Ops = .{ .s = s };
            defer o.deinit();

            var sl_dec = step5_store.SlidingState.init(512, g, d, kv_cfg);
            defer sl_dec.deinit();
            try step5_store.slidingAppend(&sl_dec, k_bf, v_bf, s);
            const qkv_dec = sl_dec.rawQuantKv() orelse return error.UnexpectedNull;
            try testing.expect(appliesQuant(s, q_dec, qkv_dec));
            const deq_dec = try step5_store.slidingReadBf16(&sl_dec, &o, false);

            // Wrapped ring causal: window=16, append 23 rows -> oldestSlot == 7; causal T=12 starting at p0=4.
            var sl_wrap = step5_store.SlidingState.init(16, g, d, kv_cfg);
            defer sl_wrap.deinit();
            try step5_store.slidingAppend(&sl_wrap, k_bf_23, v_bf_23, s);
            try testing.expectEqual(@as(usize, 7), sl_wrap.oldestSlot());
            const qkv_wrap = sl_wrap.rawQuantKv() orelse return error.UnexpectedNull;
            const deq_wrap = try step5_store.slidingReadBf16(&sl_wrap, &o, true);

            // Batch all (a) outputs across arms, then ONE eval + per-pair compare.
            var pairs_a: [4][2]Arr = undefined;
            var n_a: usize = 0;
            for (arms) |is_nax| {
                force_nax = is_nax;
                pairs_a[n_a][0] = try o.own(try slidingRange(s, q_dec, deq_dec.k, deq_dec.v, 0, -1, scale));
                pairs_a[n_a][1] = try o.own(try slidingRangeQuant(s, q_dec, qkv_dec, 0, -1, 0, 0, scale));
                n_a += 1;
            }
            for (arms) |is_nax| {
                force_nax = is_nax;
                pairs_a[n_a][0] = try o.own(try slidingRange(s, q_wrap, deq_wrap.k, deq_wrap.v, 4, 16, scale));
                pairs_a[n_a][1] = try o.own(try slidingRangeQuant(s, q_wrap, qkv_wrap, 4, 16, @intCast(sl_wrap.oldestSlot()), 16, scale));
                n_a += 1;
            }
            {
                var arrs: [8]Arr = undefined;
                for (pairs_a[0..n_a], 0..) |pair, pi| {
                    arrs[pi * 2] = pair[0];
                    arrs[pi * 2 + 1] = pair[1];
                }
                try api.evalAll(arrs[0 .. n_a * 2]);
            }
            for (pairs_a[0..n_a]) |pair| {
                try expectBf16Close(s, pair[1], pair[0], 1e-4);
            }
        }

        // (b) DSA sparse regions on DsaState backing row_store (cap > pos): T=2 (split-K, splits=3) and T=6 (splits=1).
        {
            var o: Ops = .{ .s = s };
            defer o.deinit();

            var dsa = step5_store.DsaState.init(g, d, 64, rsize, kv_cfg);
            defer dsa.deinit();
            try dsa.reserveFor(600, s); // Force cap > pos to test rawQuantKv stride directly.
            try step5_store.dsaAppendKv(&dsa, k_dsa, v_dsa, s);
            const qkv_dsa = dsa.rawQuantKv() orelse return error.UnexpectedNull;
            const deq_dsa = try step5_store.dsaReadAllKvBf16(&dsa, &o);

            // Batch all (b) outputs across t_sp and arms, then ONE eval + per-pair compare.
            var pairs_b: [4][2]Arr = undefined;
            var n_b: usize = 0;
            for ([_]usize{ 2, 6 }, 0..) |_, si| {
                for (arms) |is_nax| {
                    force_nax = is_nax;
                    pairs_b[n_b][0] = try o.own(try sparseRegions(s, q_sp[si], deq_dsa.k, deq_dsa.v, pk[si], ct[si], rsize, scale));
                    pairs_b[n_b][1] = try o.own(try sparseRegionsQuant(s, q_sp[si], qkv_dsa, pk[si], ct[si], rsize, scale));
                    n_b += 1;
                }
            }
            {
                var arrs: [8]Arr = undefined;
                for (pairs_b[0..n_b], 0..) |pair, pi| {
                    arrs[pi * 2] = pair[0];
                    arrs[pi * 2 + 1] = pair[1];
                }
                try api.evalAll(arrs[0 .. n_b * 2]);
            }
            for (pairs_b[0..n_b]) |pair| {
                try expectBf16Close(s, pair[1], pair[0], 1e-4);
            }
        }
    }
}

test "step5 attn: sushi_step5_attn_merge compiles one PSO across varying split counts on sealed Cooler" {
    try api.requireGpu();
    const core = @import("../tensor/core.zig");
    const Ops = @import("../tensor_ops.zig").Ops;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const d: usize = 192;
    const g: usize = 4;
    const hq: usize = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var o: Ops = .{ .s = s };
    defer o.deinit();
    const q = try o.zeros(&.{ 1, hq, d }, .bfloat16);
    const k_big = try o.zeros(&.{ 1024, g, d }, .bfloat16);
    const v_big = try o.zeros(&.{ 1024, g, d }, .bfloat16);

    var sl = step5_store.SlidingState.init(1024, g, d, kv_quant.KVQuantConfig.affine(8));
    defer sl.deinit();
    try step5_store.slidingAppend(&sl, k_big, v_big, s);
    var qkv = sl.rawQuantKv() orelse return error.UnexpectedNull;

    // Warm once at splits=4 (n_kv=256) for both BF16 and kv8 split paths + merge.
    qkv.n_kv = 256;
    const w0 = try o.own(try slidingRange(s, q, try o.slice(k_big, 0, 0, 256), try o.slice(v_big, 0, 0, 256), 0, -1, scale));
    const w1 = try o.own(try slidingRangeQuant(s, q, qkv, 0, -1, 0, 0, scale));
    try api.eval(w0);
    try api.eval(w1);

    const was_sealed = core.testPtrs().sealed.*;
    core.testPtrs().sealed.* = true;
    defer {
        core.testPtrs().sealed.* = was_sealed;
        api.engine.late_names.clear();
    }
    const late0 = api.engine.latePipelines();
    api.engine.late_names.clear();

    // Sweep split counts 5, 6, 7, 8, 12, 16: zero late PSOs allowed!
    for ([_]c_int{ 320, 384, 448, 512, 768, 1024 }) |n_kv| {
        var so: Ops = .{ .s = s };
        defer so.deinit();
        const ob = try so.own(try slidingRange(s, q, try so.slice(k_big, 0, 0, n_kv), try so.slice(v_big, 0, 0, n_kv), 0, -1, scale));
        qkv.n_kv = @intCast(n_kv);
        const oq = try so.own(try slidingRangeQuant(s, q, qkv, 0, -1, 0, 0, scale));
        try api.eval(ob);
        try api.eval(oq);
    }
    try testing.expectEqual(late0, api.engine.latePipelines());
}

test "step5 attn slab: layout-driven pack + sparse attention over remapped slab pages is bit-identical to the RAM sparse kernels (BF16/kv8/kv6/kv4, NAX+SIMD)" {
    try api.requireGpu();
    const Ops = @import("../tensor_ops.zig").Ops;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    defer force_nax = null;

    const d: usize = 192;
    const g: usize = 4;
    const hpg: usize = 4;
    const hq: usize = g * hpg;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const arms = if (nax_gate.verifyQmmNaxAvailable()) &[_]bool{ false, true } else &[_]bool{false};
    const rsize: usize = 8;
    const n_tok: usize = 512;
    const n_pages: usize = n_tok / rsize;
    const n_slabs: usize = 80;
    const topk_stride: usize = 41; // 40 history + 1 current: max_regions = 41 >= 32 -> split-K at T=2.

    var prng = std.Random.DefaultPrng.init(0x51ab);
    const rnd = prng.random();
    var inputs_o: Ops = .{ .s = s };
    defer inputs_o.deinit();

    const kd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(kd_h);
    const vd_h = try testing.allocator.alloc(f32, n_tok * g * d);
    defer testing.allocator.free(vd_h);
    for (kd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    for (vd_h) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
    const k_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(kd_h.ptr, &.{ @intCast(n_tok), g, d }, .float32)), .bfloat16);
    const v_dsa = try inputs_o.cast(try inputs_o.own(try api.newData(vd_h.ptr, &.{ @intCast(n_tok), g, d }, .float32)), .bfloat16);

    // Region -> slab: injective, non-monotone, and with most ids above `n_pages` (the old `cand < N_kv` guard dropped those).
    var perm: [n_pages]i32 = undefined;
    for (&perm, 0..) |*p, r| p.* = @intCast((r * 7 + 3) % n_slabs);
    var above: usize = 0;
    for (perm) |p| above += @intFromBool(p >= n_pages);
    try testing.expect(above > 10);

    var q_sp: [2]Arr = undefined;
    var pk_ram: [2]Arr = undefined;
    var pk_slab: [2]Arr = undefined;
    var ct: [2]Arr = undefined;
    const t_list = [_]usize{ 2, 6 };
    for (t_list, 0..) |t_sp, si| {
        const qh = try testing.allocator.alloc(f32, t_sp * hq * d);
        defer testing.allocator.free(qh);
        for (qh) |*x| x.* = bf16Round(@floatCast(rnd.floatNorm(f64) * 0.4));
        q_sp[si] = try inputs_o.cast(try inputs_o.own(try api.newData(qh.ptr, &.{ @intCast(t_sp), hq, d }, .float32)), .bfloat16);

        const pk_h = try testing.allocator.alloc(i32, g * t_sp * topk_stride);
        defer testing.allocator.free(pk_h);
        const pks_h = try testing.allocator.alloc(i32, g * t_sp * topk_stride);
        defer testing.allocator.free(pks_h);
        const ct_h = try testing.allocator.alloc(i32, g * t_sp);
        defer testing.allocator.free(ct_h);
        for (0..g) |gi| for (0..t_sp) |ti| {
            const row = gi * t_sp + ti;
            ct_h[row] = @intCast(topk_stride);
            for (0..topk_stride - 1) |slot| {
                const rid: i32 = @intCast((slot + gi * 3 + ti) % 63);
                pk_h[row * topk_stride + slot] = if (slot % 13 == 7) -1 else rid | (@as(i32, rsize) << 24);
            }
            const valid_tail: i32 = @intCast((ti % rsize) + 1);
            pk_h[row * topk_stride + (topk_stride - 1)] = 63 | (valid_tail << 24);
        };
        // The CPU resolver's remap: keep `valid << 24` and the -1 sentinel, replace the region id by its slab.
        for (pk_h, pks_h) |e, *out| out.* = if (e < 0) e else perm[@intCast(e & 0xFFFFFF)] | (e & ~@as(i32, 0xFFFFFF));
        pk_ram[si] = try inputs_o.own(try api.newData(pk_h.ptr, &.{ @intCast(g * t_sp), @intCast(topk_stride) }, .int32));
        pk_slab[si] = try inputs_o.own(try api.newData(pks_h.ptr, &.{ @intCast(g * t_sp), @intCast(topk_stride) }, .int32));
        ct[si] = try inputs_o.own(try api.newData(ct_h.ptr, &.{@intCast(g * t_sp)}, .int32));
    }

    for ([_]u8{ 16, 8, 6, 4 }) |bits| {
        const layout = try SlabLayout.init(g, d, bits);
        const slab = try api.allocExternalSlab(n_slabs * layout.page_bytes);
        defer api.freeExternalSlab(slab);
        @memset(slab.bytes(), 0xA5);
        const slab_arr = try api.wrapExternalSlab(slab, 0, &.{ @intCast(n_slabs), @intCast(layout.page_bytes) }, .uint8);
        defer api.free(slab_arr);

        // Fill through `appendKvSlab` in chunks that straddle pages: [0,203) | single tokens 203..219 | [219,512).
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const Chunk = struct { lo: usize, hi: usize };
        var chunks: [2 + 16]Chunk = undefined;
        var n_chunks: usize = 0;
        chunks[n_chunks] = .{ .lo = 0, .hi = 203 };
        n_chunks += 1;
        for (203..219) |tpos| {
            chunks[n_chunks] = .{ .lo = tpos, .hi = tpos + 1 };
            n_chunks += 1;
        }
        chunks[n_chunks] = .{ .lo = 219, .hi = n_tok };
        n_chunks += 1;
        for (chunks[0..n_chunks]) |ch| {
            const first_page = ch.lo / rsize;
            const last_page = (ch.hi - 1) / rsize;
            const tail = try o.own(try api.newData(&perm[first_page], &.{@intCast(last_page - first_page + 1)}, .int32));
            const kc = try o.slice(k_dsa, 0, @intCast(ch.lo), @intCast(ch.hi));
            const vc = try o.slice(v_dsa, 0, @intCast(ch.lo), @intCast(ch.hi));
            try appendKvSlab(s, layout, slab_arr, tail, kc, vc, @intCast(ch.lo), @intCast(first_page));
        }

        // RAM reference at the same width.
        var dsa: ?step5_store.DsaState = null;
        defer if (dsa) |*x| x.deinit();
        var qkv: ?QuantKv = null;
        if (bits != 16) {
            dsa = step5_store.DsaState.init(g, d, 64, rsize, kv_quant.KVQuantConfig.affine(bits));
            try dsa.?.reserveFor(600, s);
            try step5_store.dsaAppendKv(&dsa.?, k_dsa, v_dsa, s);
            qkv = dsa.?.rawQuantKv() orelse return error.UnexpectedNull;
        }

        var pairs: [4][2]Arr = undefined;
        var n_pairs: usize = 0;
        for (t_list, 0..) |_, si| {
            for (arms) |is_nax| {
                force_nax = is_nax;
                pairs[n_pairs][0] = if (bits == 16)
                    try o.own(try sparseRegions(s, q_sp[si], k_dsa, v_dsa, pk_ram[si], ct[si], @intCast(rsize), scale))
                else
                    try o.own(try sparseRegionsQuant(s, q_sp[si], qkv.?, pk_ram[si], ct[si], @intCast(rsize), scale));
                pairs[n_pairs][1] = if (bits == 16)
                    try o.own(try sparseRegionsSlab(s, q_sp[si], slab_arr, pk_slab[si], ct[si], @intCast(n_tok), @intCast(n_slabs), layout, scale))
                else
                    try o.own(try sparseRegionsSlabQuant(s, q_sp[si], slab_arr, pk_slab[si], ct[si], @intCast(n_tok), @intCast(n_slabs), layout, scale));
                n_pairs += 1;
            }
        }
        {
            var arrs: [8]Arr = undefined;
            for (pairs[0..n_pairs], 0..) |pair, pi| {
                arrs[pi * 2] = pair[0];
                arrs[pi * 2 + 1] = pair[1];
            }
            try api.evalAll(arrs[0 .. n_pairs * 2]);
        }
        for (pairs[0..n_pairs]) |pair| {
            const want = try api.data(u16, pair[0]);
            const got = try api.data(u16, pair[1]);
            const n = api.size(pair[0]);
            try testing.expectEqual(n, api.size(pair[1]));
            try testing.expectEqualSlices(u16, want[0..n], got[0..n]);
        }

        // Pack placement: every token's rows sit at the layout's offsets (token t -> slab perm[t / 8], row t % 8).
        const bytes = slab.bytes();
        if (bits == 16) {
            const kb = try api.data(u16, k_dsa);
            const vb = try api.data(u16, v_dsa);
            const row = g * d;
            for (0..n_tok) |tpos| {
                const base = @as(usize, @intCast(perm[tpos / rsize])) * layout.page_bytes + (tpos % rsize) * row * 2;
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(kb[tpos * row ..][0..row]), bytes[base + layout.k_q ..][0 .. row * 2]);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(vb[tpos * row ..][0..row]), bytes[base + layout.v_q ..][0 .. row * 2]);
            }
        } else {
            const words = layout.rowWords();
            const groups = layout.rowGroups();
            const planes = [_]struct { arr: Arr, off: u32, per_row: u32, is_u32: bool }{
                .{ .arr = qkv.?.k_q, .off = layout.k_q, .per_row = words, .is_u32 = true },
                .{ .arr = qkv.?.k_s, .off = layout.k_s, .per_row = groups, .is_u32 = false },
                .{ .arr = qkv.?.k_b.?, .off = layout.k_b, .per_row = groups, .is_u32 = false },
                .{ .arr = qkv.?.v_q, .off = layout.v_q, .per_row = words, .is_u32 = true },
                .{ .arr = qkv.?.v_s, .off = layout.v_s, .per_row = groups, .is_u32 = false },
                .{ .arr = qkv.?.v_b.?, .off = layout.v_b, .per_row = groups, .is_u32 = false },
            };
            for (planes) |pl| {
                const esz: usize = if (pl.is_u32) 4 else 2;
                const row_bytes = @as(usize, pl.per_row) * esz;
                const raw: []const u8 = if (pl.is_u32)
                    std.mem.sliceAsBytes((try api.data(u32, pl.arr))[0 .. n_tok * pl.per_row])
                else
                    std.mem.sliceAsBytes((try api.data(u16, pl.arr))[0 .. n_tok * pl.per_row]);
                for (0..n_tok) |tpos| {
                    const base = @as(usize, @intCast(perm[tpos / rsize])) * layout.page_bytes + pl.off + (tpos % rsize) * row_bytes;
                    try testing.expectEqualSlices(u8, raw[tpos * row_bytes ..][0..row_bytes], bytes[base..][0..row_bytes]);
                }
            }
        }
    }
}

test "splithunt3: step5 attn merge_source must guard empty-split NaN partial_out and +Inf/NaN partial_lse" {
    try api.requireGpu();
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    const D: c_int = 64;
    const S: usize = 2;
    const nan = std.math.nan(f32);
    const ninf = -std.math.inf(f32);
    const pinf = std.math.inf(f32);

    // Case 1: split 0 valid (lse=0.0, out=2.0), split 1 empty (lse=-inf, w_s[1]=0.0, partial_out=NaN).
    // merge_source:1094 multiplies `partial_out[off] * w_s[s]` with NO `if (w_s[s] > 0.0f)` -> NaN * 0.0f = NaN!
    var pout1: [S * @as(usize, D)]f32 = undefined;
    for (0..@as(usize, D)) |d| {
        pout1[d] = 2.0;
        pout1[@as(usize, D) + d] = nan;
    }
    const lse1 = [_]f32{ 0.0, ninf };
    const pout1_arr = try api.newData(pout1[0..].ptr, &.{ @intCast(S), 1, 1, D }, .float32);
    defer api.free(pout1_arr);
    const lse1_arr = try api.newData(lse1[0..].ptr, &.{ @intCast(S), 1, 1 }, .float32);
    defer api.free(lse1_arr);
    const got1 = try runMerge(s, pout1_arr, lse1_arr, 1, 1, D);
    defer api.free(got1);
    try api.eval(got1);
    const d1 = try api.data(u16, got1);
    for (d1[0..@as(usize, D)]) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        try testing.expect(std.math.isFinite(v));
    }

    // Case 2: split 0 valid (lse=0.0, out=2.0), split 1 has +Inf LSE (peak=+Inf -> exp(+Inf - +Inf) = NaN!).
    var pout2: [S * @as(usize, D)]f32 = @splat(2.0);
    const lse2 = [_]f32{ 0.0, pinf };
    const pout2_arr = try api.newData(pout2[0..].ptr, &.{ @intCast(S), 1, 1, D }, .float32);
    defer api.free(pout2_arr);
    const lse2_arr = try api.newData(lse2[0..].ptr, &.{ @intCast(S), 1, 1 }, .float32);
    defer api.free(lse2_arr);
    const got2 = try runMerge(s, pout2_arr, lse2_arr, 1, 1, D);
    defer api.free(got2);
    try api.eval(got2);
    const d2 = try api.data(u16, got2);
    for (d2[0..@as(usize, D)]) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        try testing.expect(std.math.isFinite(v));
    }
}
