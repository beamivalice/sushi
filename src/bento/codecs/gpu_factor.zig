//! `--factor-precision 32`: the block-LDL factor of `quantize.ldlFactor` computed in float32 on the GPU for
//! a bank of Hessians via direct Metal (`metal_ctx`). The float64 CPU factor stays the default and the oracle.
//!
//! Uses 3 fixed safe-math Metal pipelines (`ldl_full`, `ldl_panel`, `ldl_syrk`) compiled once per process,
//! unified-memory buffers written/read directly by CPU workers, and a single serial command buffer executing
//! in-place trailing SYRK updates and direct panel writes into `L` with fused pivot + finiteness checks.
const std = @import("std");
const metal_ctx = @import("../core/metal_ctx.zig");
const metal = metal_ctx.metal;
const quantize = @import("quantize.zig");
const stages_mod = @import("../core/stages.zig");
const pool_mod = @import("../core/pool.zig");
const types = @import("types.zig");
const expectError = @import("../core/test_expect.zig").expectError;

pub const Error = metal.Error || error{
    ShapeMismatch,
    GeometryUnsupported,
    HessianNotPositiveDefinite,
    OutOfMemory,
};

/// 64 factors on the CPU in float64 (the default and the oracle); 32 factors on the GPU in float32.
pub const Precision = types.gpu_factor.Precision;
pub const Stats = types.gpu_factor.Stats;

pub const Options = struct {
    gpu_retries: usize = quantize.max_cholesky_retries,
    chunk_elems: usize = 32 * 4096 * 4096,
    max_threads: u32 = device_threads,
};

const block = 16;
const nb_block = 256;
// The most a threadgroup can hold on any Apple GPU; a pipeline may allow fewer.
const device_threads = 1024;
const simd_width = 32;
// The kernel loads a 16x16 tile with one thread per element.
const min_threads = 256;

const FullParams = extern struct {
    pub const metal_abi: metal.abi.ParamsTag = .generated;
    n: u32,
    threads: u32,
};

const PanelParams = extern struct {
    pub const metal_abi: metal.abi.ParamsTag = .generated;
    n: u32,
    j0: u32,
    nb: u32,
    threads: u32,
};

const SyrkParams = extern struct {
    pub const metal_abi: metal.abi.ParamsTag = .generated;
    n: u32,
    j_next: u32,
    nb: u32,
    _pad: u32 = 0,
};

/// Single-library MSL source for all 3 fixed block-LDL pipelines, compiled once with `MTLMathModeSafe`.
const ldl_msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
++ metal.abi.mslStruct(FullParams, "FullParams") ++
    metal.abi.mslStruct(PanelParams, "PanelParams") ++
    metal.abi.mslStruct(SyrkParams, "SyrkParams") ++
    \\
    \\inline bool chol_inverse16(threadgroup float* t, threadgroup float* inv) {
    \\    bool ok = true;
    \\    for (int j = 0; j < 16; ++j) {
    \\        float d = t[j * 16 + j];
    \\        for (int k = 0; k < j; ++k) d -= t[j * 16 + k] * t[j * 16 + k];
    \\        if (!(d > 0.0f) || !isfinite(d)) { ok = false; d = 1.0f; }
    \\        float r = metal::precise::sqrt(d);
    \\        t[j * 16 + j] = r;
    \\        for (int i = j + 1; i < 16; ++i) {
    \\            float v = t[i * 16 + j];
    \\            for (int k = 0; k < j; ++k) v -= t[i * 16 + k] * t[j * 16 + k];
    \\            t[i * 16 + j] = metal::precise::divide(v, r);
    \\        }
    \\    }
    \\    for (int i = 0; i < 16; ++i) {
    \\        for (int j = 0; j < 16; ++j) inv[i * 16 + j] = 0.0f;
    \\    }
    \\    for (int col = 0; col < 16; ++col) {
    \\        inv[col * 16 + col] = metal::precise::divide(1.0f, t[col * 16 + col]);
    \\        for (int row = col + 1; row < 16; ++row) {
    \\            float sum = 0.0f;
    \\            for (int m = col; m < row; ++m) sum += t[row * 16 + m] * inv[m * 16 + col];
    \\            inv[row * 16 + col] = metal::precise::divide(-sum, t[row * 16 + row]);
    \\        }
    \\    }
    \\    return ok;
    \\}
    \\
    \\inline bool finish_row(const device float* a_row, thread const float* acc, threadgroup const float* inv, device float* w_row, device float* l_row) {
    \\    float col[16];
    \\    float w[16];
    \\    bool finite = true;
    \\    for (int c = 0; c < 16; ++c) col[c] = a_row[c] - acc[c];
    \\    for (int i = 0; i < 16; ++i) {
    \\        float sum = 0.0f;
    \\        for (int c = 0; c <= i; ++c) sum += col[c] * inv[i * 16 + c];
    \\        w[i] = sum;
    \\        w_row[i] = sum;
    \\    }
    \\    for (int i = 0; i < 16; ++i) {
    \\        float sum = 0.0f;
    \\        for (int c = i; c < 16; ++c) sum += w[c] * inv[c * 16 + i];
    \\        if (!isfinite(sum)) finite = false;
    \\        l_row[i] = sum;
    \\    }
    \\    return finite;
    \\}
    \\
    \\kernel void ldl_full(
    \\    const device float* a [[buffer(0)]],
    \\    device float* l [[buffer(1)]],
    \\    device float* w [[buffer(2)]],
    \\    device uint* good_out [[buffer(3)]],
    \\    constant FullParams& p [[buffer(4)]],
    \\    device float* d_out [[buffer(5)]],
    \\    uint tid [[thread_position_in_threadgroup]],
    \\    uint mat_u [[threadgroup_position_in_grid]])
    \\{
    \\    constexpr int KC = 256;
    \\    const int N = (int)p.n;
    \\    const int T = (int)p.threads;
    \\    const size_t mat = (size_t)mat_u;
    \\    const device float* ab = a + mat * (size_t)N * (size_t)N;
    \\    device float* wb = w + mat * (size_t)N * (size_t)N;
    \\    device float* lb = l + mat * (size_t)N * (size_t)N;
    \\    device float* db = d_out + mat * (size_t)N * 16;
    \\    threadgroup float4 top[16 * (KC / 4)];
    \\    threadgroup float tile[256];
    \\    threadgroup float inv[256];
    \\    threadgroup atomic_uint good_tg;
    \\    if (tid == 0u) atomic_store_explicit(&good_tg, 1u, memory_order_relaxed);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    bool local_ok = true;
    \\    const int rr = (int)(tid >> 4);
    \\    const int cc = (int)(tid & 15u);
    \\    for (int j = 0; j < N / 16; ++j) {
    \\        const int c0 = j * 16;
    \\        const int rows_below = N - c0 - 16;
    \\        for (int idx = (int)tid; idx < (c0 + 16) * 16; idx += T) {
    \\            lb[(size_t)(idx >> 4) * (size_t)N + (size_t)(c0 + (idx & 15))] = 0.0f;
    \\        }
    \\        const int waves = rows_below > 0 ? (rows_below + 2 * T - 1) / (2 * T) : 1;
    \\        for (int wave = 0; wave < waves; ++wave) {
    \\            const int r_a = c0 + 16 + wave * 2 * T + (int)tid;
    \\            const int r_b = r_a + T;
    \\            const int s_a = min(r_a, N - 1);
    \\            const int s_b = min(r_b, N - 1);
    \\            float acc_a[16];
    \\            float acc_b[16];
    \\            for (int c = 0; c < 16; ++c) { acc_a[c] = 0.0f; acc_b[c] = 0.0f; }
    \\            float dacc = 0.0f;
    \\            for (int k0 = 0; k0 < c0; k0 += KC) {
    \\                const int kc = min(KC, c0 - k0);
    \\                const int kv = kc / 4;
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                for (int idx = (int)tid; idx < 16 * kv; idx += T) {
    \\                    const int row = idx / kv;
    \\                    const int col4 = idx - row * kv;
    \\                    top[row * (KC / 4) + col4] = ((const device float4*)(wb + (size_t)(c0 + row) * (size_t)N + k0))[col4];
    \\                }
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                const device float4* pa = (const device float4*)(wb + (size_t)s_a * (size_t)N + k0);
    \\                const device float4* pb = (const device float4*)(wb + (size_t)s_b * (size_t)N + k0);
    \\                for (int kk = 0; kk < kv; ++kk) {
    \\                    const float4 va = pa[kk];
    \\                    const float4 vb = pb[kk];
    \\                    for (int c = 0; c < 16; ++c) {
    \\                        const float4 t = top[c * (KC / 4) + kk];
    \\                        acc_a[c] += dot(va, t);
    \\                        acc_b[c] += dot(vb, t);
    \\                    }
    \\                    if (wave == 0 && tid < 256u) dacc += dot(top[rr * (KC / 4) + kk], top[cc * (KC / 4) + kk]);
    \\                }
    \\            }
    \\            if (wave == 0) {
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                if (tid < 256u) tile[tid] = ab[(size_t)(c0 + rr) * (size_t)N + (size_t)(c0 + cc)] - dacc;
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                if (tid == 0u && !chol_inverse16(tile, inv)) atomic_store_explicit(&good_tg, 0u, memory_order_relaxed);
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                if (tid < 256u) db[(size_t)c0 * 16 + tid] = (cc <= rr) ? tile[tid] : 0.0f;
    \\            }
    \\            if (r_a < N) {
    \\                if (!finish_row(ab + (size_t)r_a * (size_t)N + c0, acc_a, inv, wb + (size_t)r_a * (size_t)N + c0, lb + (size_t)r_a * (size_t)N + c0)) local_ok = false;
    \\            }
    \\            if (r_b < N) {
    \\                if (!finish_row(ab + (size_t)r_b * (size_t)N + c0, acc_b, inv, wb + (size_t)r_b * (size_t)N + c0, lb + (size_t)r_b * (size_t)N + c0)) local_ok = false;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    \\    }
    \\    if (!local_ok) atomic_store_explicit(&good_tg, 0u, memory_order_relaxed);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0u) good_out[mat] = atomic_load_explicit(&good_tg, memory_order_relaxed);
    \\}
    \\
    \\kernel void ldl_panel(
    \\    const device float* a [[buffer(0)]],
    \\    device float* l [[buffer(1)]],
    \\    device float* w [[buffer(2)]],
    \\    device uint* good_out [[buffer(3)]],
    \\    constant PanelParams& p [[buffer(4)]],
    \\    device float* d_out [[buffer(5)]],
    \\    uint tid [[thread_position_in_threadgroup]],
    \\    uint mat_u [[threadgroup_position_in_grid]])
    \\{
    \\    constexpr int NB = 256;
    \\    const int N = (int)p.n;
    \\    const int J0 = (int)p.j0;
    \\    const int M = N - J0;
    \\    const int T = (int)p.threads;
    \\    const size_t mat = (size_t)mat_u;
    \\    const device float* ab = a + mat * (size_t)N * (size_t)N;
    \\    device float* lb = l + mat * (size_t)N * (size_t)N;
    \\    device float* wb = w + mat * (size_t)N * (size_t)NB;
    \\    device float* db = d_out + mat * (size_t)N * 16 + (size_t)J0 * 16;
    \\    threadgroup float4 top[16 * (NB / 4)];
    \\    threadgroup float tile[256];
    \\    threadgroup float inv[256];
    \\    threadgroup atomic_uint good_tg;
    \\    if (tid == 0u) atomic_store_explicit(&good_tg, 1u, memory_order_relaxed);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    bool local_ok = true;
    \\    const int rr = (int)(tid >> 4);
    \\    const int cc = (int)(tid & 15u);
    \\    for (int j = 0; j < NB / 16; ++j) {
    \\        const int c0 = j * 16;
    \\        const int rows_below = M - c0 - 16;
    \\        // Zero every entry above and on the 16x16 diagonal block for columns [J0+c0 .. J0+c0+16).
    \\        for (int idx = (int)tid; idx < (J0 + c0 + 16) * 16; idx += T) {
    \\            lb[(size_t)(idx >> 4) * (size_t)N + (size_t)(J0 + c0 + (idx & 15))] = 0.0f;
    \\        }
    \\        const int waves = rows_below > 0 ? (rows_below + 2 * T - 1) / (2 * T) : 1;
    \\        for (int wave = 0; wave < waves; ++wave) {
    \\            const int r_a = c0 + 16 + wave * 2 * T + (int)tid;
    \\            const int r_b = r_a + T;
    \\            const int s_a = min(r_a, M - 1);
    \\            const int s_b = min(r_b, M - 1);
    \\            float acc_a[16];
    \\            float acc_b[16];
    \\            for (int c = 0; c < 16; ++c) { acc_a[c] = 0.0f; acc_b[c] = 0.0f; }
    \\            float dacc = 0.0f;
    \\            if (c0 > 0) {
    \\                const int kv = c0 / 4;
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                for (int idx = (int)tid; idx < 16 * kv; idx += T) {
    \\                    const int row = idx / kv;
    \\                    const int col4 = idx - row * kv;
    \\                    top[row * (NB / 4) + col4] = ((const device float4*)(wb + (size_t)(c0 + row) * (size_t)NB))[col4];
    \\                }
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                const device float4* pa = (const device float4*)(wb + (size_t)s_a * (size_t)NB);
    \\                const device float4* pb = (const device float4*)(wb + (size_t)s_b * (size_t)NB);
    \\                for (int kk = 0; kk < kv; ++kk) {
    \\                    const float4 va = pa[kk];
    \\                    const float4 vb = pb[kk];
    \\                    for (int c = 0; c < 16; ++c) {
    \\                        const float4 t = top[c * (NB / 4) + kk];
    \\                        acc_a[c] += dot(va, t);
    \\                        acc_b[c] += dot(vb, t);
    \\                    }
    \\                    if (wave == 0 && tid < 256u) dacc += dot(top[rr * (NB / 4) + kk], top[cc * (NB / 4) + kk]);
    \\                }
    \\            }
    \\            if (wave == 0) {
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                const int hi_i = max(rr, cc);
    \\                const int lo_i = min(rr, cc);
    \\                if (tid < 256u) tile[tid] = ab[(size_t)(J0 + c0 + hi_i) * (size_t)N + (size_t)(J0 + c0 + lo_i)] - dacc;
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                if (tid == 0u && !chol_inverse16(tile, inv)) atomic_store_explicit(&good_tg, 0u, memory_order_relaxed);
    \\                threadgroup_barrier(mem_flags::mem_threadgroup);
    \\                if (tid < 256u) db[(size_t)c0 * 16 + tid] = (cc <= rr) ? tile[tid] : 0.0f;
    \\            }
    \\            if (r_a < M) {
    \\                if (!finish_row(ab + (size_t)(J0 + r_a) * (size_t)N + (size_t)(J0 + c0), acc_a, inv, wb + (size_t)r_a * (size_t)NB + c0, lb + (size_t)(J0 + r_a) * (size_t)N + (size_t)(J0 + c0))) local_ok = false;
    \\            }
    \\            if (r_b < M) {
    \\                if (!finish_row(ab + (size_t)(J0 + r_b) * (size_t)N + (size_t)(J0 + c0), acc_b, inv, wb + (size_t)r_b * (size_t)NB + c0, lb + (size_t)(J0 + r_b) * (size_t)N + (size_t)(J0 + c0))) local_ok = false;
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    \\    }
    \\    if (!local_ok) atomic_store_explicit(&good_tg, 0u, memory_order_relaxed);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0u && atomic_load_explicit(&good_tg, memory_order_relaxed) == 0u) good_out[mat] = 0u;
    \\}
    \\
    \\// Exact IEEE-754 float32 symmetric in-place trailing update:
    \\// A[j_next:, j_next:] -= W[NB:, :] @ W[NB:, :]^T (lower triangle only; race-free in-place).
    \\kernel void ldl_syrk(
    \\    device float* a [[buffer(0)]],
    \\    const device float* w [[buffer(1)]],
    \\    constant SyrkParams& p [[buffer(2)]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]])
    \\{
    \\    constexpr uint NB = 256u;
    \\    const uint tid = tid2.x;
    \\    const uint N = p.n;
    \\    const uint j_next = p.j_next;
    \\    const uint ti = tg_pos.x;
    \\    const size_t mat = (size_t)tg_pos.y;
    \\    uint tr = uint((sqrt(float(8u * ti + 1u)) - 1.0f) * 0.5f);
    \\    while ((tr + 1u) * (tr + 2u) / 2u <= ti) tr++;
    \\    while (tr * (tr + 1u) / 2u > ti) tr--;
    \\    const uint tc = ti - tr * (tr + 1u) / 2u;
    \\    const uint r0 = tr * 64u;
    \\    const uint c0 = tc * 64u;
    \\    const uint sg = tid >> 5u;
    \\    const uint sg_r = sg >> 1u;
    \\    const uint sg_c = sg & 1u;
    \\    device float* ab = a + mat * (size_t)N * (size_t)N;
    \\    const device float* wb = w + mat * (size_t)N * (size_t)NB + (size_t)NB * (size_t)NB;
    \\    threadgroup float smem[4096];
    \\    threadgroup float* As = smem;
    \\    threadgroup float* Bs = smem + 2048;
    \\    simdgroup_float8x8 acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i)
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    for (uint k0 = 0u; k0 < NB; k0 += 32u) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint e = tid; e < 512u; e += 128u) {
    \\            const uint lr = e >> 3u;
    \\            const uint lc4 = e & 7u;
    \\            ((threadgroup float4*)As)[e] = ((const device float4*)(wb + (size_t)(r0 + lr) * (size_t)NB + k0))[lc4];
    \\            ((threadgroup float4*)Bs)[e] = ((const device float4*)(wb + (size_t)(c0 + lr) * (size_t)NB + k0))[lc4];
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for (uint kk = 0u; kk < 32u; kk += 8u) {
    \\            simdgroup_float8x8 af[4], bf[4];
    \\            #pragma clang loop unroll(full)
    \\            for (int i = 0; i < 4; ++i) simdgroup_load(af[i], As + (sg_r * 32u + uint(i) * 8u) * 32u + kk, 32u);
    \\            #pragma clang loop unroll(full)
    \\            for (int j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_c * 32u + uint(j) * 8u) * 32u + kk, 32u, ulong2(0), true);
    \\            #pragma clang loop unroll(full)
    \\            for (int i = 0; i < 4; ++i)
    \\                #pragma clang loop unroll(full)
    \\                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 4; ++i)
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j)
    \\            simdgroup_store(acc[i][j], smem + (sg_r * 32u + uint(i) * 8u) * 64u + (sg_c * 32u + uint(j) * 8u), 64u);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint e = tid; e < 4096u; e += 128u) {
    \\        const uint lr = e >> 6u;
    \\        const uint lc = e & 63u;
    \\        const uint gr = r0 + lr;
    \\        const uint gc = c0 + lc;
    \\        if (tr > tc || gr >= gc) {
    \\            ab[(size_t)(j_next + gr) * (size_t)N + (size_t)(j_next + gc)] -= smem[e];
    \\        }
    \\    }
    \\}
;

const Pipelines = struct {
    full: metal.Pipeline,
    panel: metal.Pipeline,
    syrk: metal.Pipeline,
};

fn getPipelines(ctx: *metal_ctx.Ctx) Error!Pipelines {
    try ctx.compileEntries("gpu_factor_v2", ldl_msl_source, &.{ "ldl_full", "ldl_panel", "ldl_syrk" }, true);
    return .{
        .full = ctx.getCached("gpu_factor_v2:ldl_full") orelse return error.MetalCompile,
        .panel = ctx.getCached("gpu_factor_v2:ldl_panel") orelse return error.MetalCompile,
        .syrk = ctx.getCached("gpu_factor_v2:ldl_syrk") orelse return error.MetalCompile,
    };
}

fn clampThreads(want: u32, pipe_max: usize) Error!u32 {
    if (pipe_max < min_threads) return error.GeometryUnsupported;
    const hw_cap: u32 = @intCast(@min(pipe_max, device_threads));
    const clamped = @min(want, hw_cap) / simd_width * simd_width;
    return @max(min_threads, clamped);
}

fn parallelCopyToUnified(dst_all: []f32, damped: []const []const f32, means: []const f64, batch: []const usize, n: usize, attempt: usize) void {
    const nn = n * n;
    const Ctx = struct {
        dst_all: []f32,
        damped: []const []const f32,
        means: []const f64,
        batch: []const usize,
        n: usize,
        nn: usize,
        attempt: usize,
        next: std.atomic.Value(usize) = .init(0),
        fn run(self: *@This()) void {
            while (true) {
                const slot = self.next.fetchAdd(1, .monotonic);
                if (slot >= self.batch.len) return;
                const idx = self.batch[slot];
                const dst = self.dst_all[slot * self.nn ..][0..self.nn];
                @memcpy(dst, self.damped[idx]);
                if (quantize.gScaleV2Enabled()) {
                    const shift = quantize.retryShift(self.means[idx], self.attempt);
                    for (0..self.n) |i| {
                        dst[i * self.n + i] = @floatCast(@as(f64, dst[i * self.n + i]) + shift);
                        for (0..i) |j| {
                            dst[i * self.n + j] = @floatCast(0.5 * (@as(f64, dst[i * self.n + j]) + dst[j * self.n + i]));
                        }
                    }
                } else if (self.attempt > 0) {
                    const bump = quantize.retryBump(self.means[idx]);
                    for (0..self.n) |i| for (0..self.attempt) |_| {
                        dst[i * self.n + i] += bump;
                    };
                }
            }
        }
    };
    var ctx = Ctx{ .dst_all = dst_all, .damped = damped, .means = means, .batch = batch, .n = n, .nn = nn, .attempt = attempt };
    const n_workers = @min(batch.len, 8);
    if (n_workers <= 1 or nn < 256 * 256) {
        ctx.run();
        return;
    }
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < n_workers) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
    }
    ctx.run();
    for (threads[0..spawned]) |th| th.join();
}

fn parallelCopyOut(allocator: std.mem.Allocator, ls: [][]f32, diag_bs: ?[][]f32, l_ptr: [*]const f32, d_ptr: [*]const f32, batch: []const usize, good: [*]u32, n: usize) Error!void {
    const nn = n * n;
    const nd = n * block;
    for (batch, 0..) |idx, slot| {
        if (good[slot] == 0) continue;
        if (quantize.gScaleV2Enabled()) {
            const db_slice = d_ptr[slot * nd ..][0..nd];
            if (!(quantize.blockDiagCondSqrt(db_slice, n) <= quantize.max_cholesky_cond_sqrt)) {
                good[slot] = 0;
                continue;
            }
        }
        ls[idx] = try allocator.alloc(f32, nn);
        if (diag_bs) |dbs| dbs[idx] = try allocator.alloc(f32, nd);
    }
    const Ctx = struct {
        ls: [][]f32,
        diag_bs: ?[][]f32,
        l_ptr: [*]const f32,
        d_ptr: [*]const f32,
        batch: []const usize,
        good: [*]const u32,
        nn: usize,
        nd: usize,
        next: std.atomic.Value(usize) = .init(0),
        fn run(self: *@This()) void {
            while (true) {
                const slot = self.next.fetchAdd(1, .monotonic);
                if (slot >= self.batch.len) return;
                if (self.good[slot] == 0) continue;
                const idx = self.batch[slot];
                @memcpy(self.ls[idx], self.l_ptr[slot * self.nn ..][0..self.nn]);
                if (self.diag_bs) |dbs| @memcpy(dbs[idx], self.d_ptr[slot * self.nd ..][0..self.nd]);
            }
        }
    };
    var ctx = Ctx{ .ls = ls, .diag_bs = diag_bs, .l_ptr = l_ptr, .d_ptr = d_ptr, .batch = batch, .good = good, .nn = nn, .nd = nd };
    const n_workers = @min(batch.len, 8);
    if (n_workers <= 1 or nn < 256 * 256) {
        ctx.run();
        return;
    }
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < n_workers) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
    }
    ctx.run();
    for (threads[0..spawned]) |th| th.join();
}

/// Factors every Hessian of `damped` (each `n` x `n`, already through `quantize.dampDiagonal`, whose mean is in
/// `means`) into `ls`, which the caller frees. A matrix whose float32 pivot fails is retried with the CPU
/// path's diagonal bump, then falls back to the float64 factor.
pub fn factorBatch(
    allocator: std.mem.Allocator,
    damped: []const []const f32,
    means: []const f64,
    n: usize,
    opts: Options,
    stats: *Stats,
    ls: [][]f32,
) Error!void {
    return factorBatchWithDiag(allocator, damped, means, n, opts, stats, ls, null);
}

pub fn factorBatchWithDiag(
    allocator: std.mem.Allocator,
    damped: []const []const f32,
    means: []const f64,
    n: usize,
    opts: Options,
    stats: *Stats,
    ls: [][]f32,
    diag_bs: ?[][]f32,
) Error!void {
    if (n == 0 or n % block != 0) return error.GeometryUnsupported;
    if (damped.len != means.len or damped.len != ls.len) return error.ShapeMismatch;
    if (diag_bs) |dbs| if (dbs.len != damped.len) return error.ShapeMismatch;
    const nn = std.math.mul(usize, n, n) catch return error.ShapeMismatch;
    for (damped) |h| if (h.len != nn) return error.ShapeMismatch;
    for (ls) |*l| l.* = &.{};
    if (diag_bs) |dbs| {
        for (dbs) |*db| db.* = &.{};
    }
    errdefer {
        for (ls) |*l| {
            allocator.free(l.*);
            l.* = &.{};
        }
        if (diag_bs) |dbs| {
            for (dbs) |*db| {
                allocator.free(db.*);
                db.* = &.{};
            }
        }
    }
    if (damped.len == 0) return;

    const t0 = stages_mod.nowNs();
    defer stats.ns += stages_mod.nowNs() - t0;

    const ctx = try metal_ctx.default();
    const pipes = try getPipelines(ctx);
    const blocked = n >= 512 and n % nb_block == 0;
    const threads = try clampThreads(opts.max_threads, if (blocked) pipes.panel.max_threads else pipes.full.max_threads);

    const per_chunk = @max(1, opts.chunk_elems / (n * n));
    const max_batch = @min(damped.len, per_chunk);
    const mat_bytes = max_batch * n * n * @sizeOf(f32);
    const w_bytes = if (blocked) max_batch * n * nb_block * @sizeOf(f32) else mat_bytes;
    const d_bytes = max_batch * n * block * @sizeOf(f32);
    const good_bytes = max_batch * @sizeOf(u32);

    const a_entry = try ctx.acquirePooled(mat_bytes);
    defer ctx.releasePooled(a_entry);
    const l_entry = try ctx.acquirePooled(mat_bytes);
    defer ctx.releasePooled(l_entry);
    const w_entry = try ctx.acquirePooled(w_bytes);
    defer ctx.releasePooled(w_entry);
    const d_entry = try ctx.acquirePooled(d_bytes);
    defer ctx.releasePooled(d_entry);
    const good_entry = try ctx.acquirePooled(good_bytes);
    defer ctx.releasePooled(good_entry);

    const a_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a_entry.buf.bytes()[0..mat_bytes]));
    const l_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, l_entry.buf.bytes()[0..mat_bytes]));
    const d_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, d_entry.buf.bytes()[0..d_bytes]));
    const good_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, good_entry.buf.bytes()[0..good_bytes]));

    const pending = try allocator.alloc(usize, damped.len);
    defer allocator.free(pending);
    for (pending, 0..) |*p, i| p.* = i;
    var live: usize = pending.len;
    var attempt: usize = 0;

    while (live > 0) : (attempt += 1) {
        var failed: usize = 0;
        var start: usize = 0;
        while (start < live) : (start += per_chunk) {
            const batch = pending[start..@min(live, start + per_chunk)];
            const count = batch.len;
            parallelCopyToUnified(a_f32[0 .. count * n * n], damped, means, batch, n, attempt);
            @memset(good_u32[0..count], 1);

            const pass = ctx.begin();
            if (blocked) {
                const steps = n / nb_block;
                for (0..steps) |jb| {
                    const j0 = jb * nb_block;
                    if (jb > 0 and !pass.isMetal4()) pass.memoryBarrier();
                    pass.pipeline(pipes.panel);
                    pass.buffer(a_entry.buf, 0, 0);
                    pass.buffer(l_entry.buf, 0, 1);
                    pass.buffer(w_entry.buf, 0, 2);
                    pass.buffer(good_entry.buf, 0, 3);
                    pass.constant(PanelParams{
                        .n = @intCast(n),
                        .j0 = @intCast(j0),
                        .nb = nb_block,
                        .threads = threads,
                    }, 4);
                    pass.buffer(d_entry.buf, 0, 5);
                    pass.dispatchGroups(.{ .x = count }, .{ .x = threads });

                    if (jb + 1 < steps) {
                        const j_next = j0 + nb_block;
                        const m2 = n - j_next;
                        const tm = m2 / 64;
                        const num_tri = tm * (tm + 1) / 2;
                        if (!pass.isMetal4()) pass.memoryBarrier();
                        pass.pipeline(pipes.syrk);
                        pass.buffer(a_entry.buf, 0, 0);
                        pass.buffer(w_entry.buf, 0, 1);
                        pass.constant(SyrkParams{
                            .n = @intCast(n),
                            .j_next = @intCast(j_next),
                            .nb = nb_block,
                        }, 2);
                        pass.dispatchGroups(.{ .x = num_tri, .y = count }, .{ .x = 128 });
                    }
                }
            } else {
                pass.pipeline(pipes.full);
                pass.buffer(a_entry.buf, 0, 0);
                pass.buffer(l_entry.buf, 0, 1);
                pass.buffer(w_entry.buf, 0, 2);
                pass.buffer(good_entry.buf, 0, 3);
                pass.constant(FullParams{
                    .n = @intCast(n),
                    .threads = threads,
                }, 4);
                pass.buffer(d_entry.buf, 0, 5);
                pass.dispatchGroups(.{ .x = count }, .{ .x = threads });
            }
            try pass.commit().wait();

            try parallelCopyOut(allocator, ls, diag_bs, l_f32.ptr, d_f32.ptr, batch, good_u32.ptr, n);
            for (batch, 0..) |idx, slot| {
                if (good_u32[slot] == 0) {
                    pending[failed] = idx;
                    failed += 1;
                }
            }
        }
        live = 0;
        for (pending[0..failed]) |idx| {
            if (attempt < opts.gpu_retries and means[idx] > 0) {
                pending[live] = idx;
                live += 1;
                stats.retries += 1;
                continue;
            }
            const copy = try allocator.dupe(f32, damped[idx]);
            defer allocator.free(copy);
            const db_opt: ?[]f32 = if (diag_bs != null) try allocator.alloc(f32, n * block) else null;
            errdefer if (db_opt) |db| allocator.free(db);
            ls[idx] = quantize.ldlFactorDampedWithDiagOn(null, allocator, copy, n, means[idx], db_opt) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.HessianNotPositiveDefinite,
            };
            if (diag_bs) |dbs| dbs[idx] = db_opt.?;
            stats.fallbacks += 1;
        }
    }
}

/// A low-rank Hessian with log-normal channel scales; `spike` adds a rank-one outlier of that many times
/// mean(diag) * n eigenvalue, the shape of a massive-activation channel.
pub fn spdHessian(allocator: std.mem.Allocator, r: std.Random, n: usize, rank: usize, spike: f32) ![]f32 {
    const g = try allocator.alloc(f32, n * rank);
    defer allocator.free(g);
    for (g) |*v| v.* = r.floatNorm(f32);
    const scale = try allocator.alloc(f32, n);
    defer allocator.free(scale);
    for (scale) |*v| v.* = @exp(0.5 * r.floatNorm(f32));
    const h = try allocator.alloc(f32, n * n);
    if (comptime @import("builtin").os.tag == .macos) {
        const blas = struct {
            extern "c" fn cblas_ssyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, beta: f32, c: [*]f32, ldc: c_int) void;
        };
        blas.cblas_ssyrk(101, 122, 111, @intCast(n), @intCast(rank), 1.0, g.ptr, @intCast(rank), 0.0, h.ptr, @intCast(n));
        for (0..n) |i| {
            const si = scale[i];
            for (0..i + 1) |j| {
                const v = h[i * n + j] * si * scale[j];
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
        }
    } else {
        for (0..n) |i| for (0..i + 1) |j| {
            var acc: f32 = 0;
            for (g[i * rank ..][0..rank], g[j * rank ..][0..rank]) |x, y| acc += x * y;
            const v = acc * scale[i] * scale[j];
            h[i * n + j] = v;
            h[j * n + i] = v;
        };
    }
    if (spike > 0) {
        const dir = try allocator.alloc(f32, n);
        defer allocator.free(dir);
        for (dir) |*v| v.* = r.floatNorm(f32);
        var mean: f32 = 0;
        for (0..n) |i| mean += h[i * n + i];
        mean /= @floatFromInt(n);
        for (0..n) |i| for (0..n) |j| {
            h[i * n + j] += spike * mean * dir[i] * dir[j];
        };
    }
    return h;
}

// Measured on this test's spectra (log-normal channel scales, a rank-one outlier of 0.5 * n * mean(diag)):
// 4e-6 / 8e-5 relative to the float64 factor at n = 256 / 2560 and 2e-7 for the reconstruction. The bounds keep
// a factor of five.
const bound_frob_small = 2e-5;
const bound_max_small = 3e-5;
const bound_frob_large = 4e-4;
const bound_max_large = 3e-4;
const bound_recon = 1e-6;

const Compared = struct { max_abs: f64, max_ref: f64, frob_rel: f64 };

fn compare(got: []const f32, want: []const f32) Compared {
    var max_abs: f64 = 0;
    var max_ref: f64 = 0;
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        max_abs = @max(max_abs, @abs(d));
        max_ref = @max(max_ref, @abs(@as(f64, b)));
        num += d * d;
        den += @as(f64, b) * @as(f64, b);
    }
    return .{ .max_abs = max_abs, .max_ref = max_ref, .frob_rel = @sqrt(num / den) };
}

const Bank = struct {
    allocator: std.mem.Allocator,
    raw: [][]f32,
    damped: [][]f32,
    means: []f64,
    ls: [][]f32,

    fn init(allocator: std.mem.Allocator, seed: u64, count: usize, n: usize, rank: usize, spike: f32) !Bank {
        var prng = std.Random.DefaultPrng.init(seed);
        var self = Bank{
            .allocator = allocator,
            .raw = try allocator.alloc([]f32, count),
            .damped = try allocator.alloc([]f32, count),
            .means = try allocator.alloc(f64, count),
            .ls = try allocator.alloc([]f32, count),
        };
        for (0..count) |b| {
            self.raw[b] = try spdHessian(allocator, prng.random(), n, rank, spike);
            self.damped[b] = try allocator.dupe(f32, self.raw[b]);
            self.means[b] = quantize.dampDiagonal(self.damped[b], n);
            self.ls[b] = &.{};
        }
        return self;
    }

    fn deinit(self: *Bank) void {
        for (self.raw, self.damped, self.ls) |r, d, l| {
            self.allocator.free(r);
            self.allocator.free(d);
            self.allocator.free(l);
        }
        self.allocator.free(self.raw);
        self.allocator.free(self.damped);
        self.allocator.free(self.means);
        self.allocator.free(self.ls);
    }

    fn view(self: *const Bank) []const []const f32 {
        return @ptrCast(self.damped);
    }
};

test "gpu_factor: float32 matches the float64 factor on a bank of SPD Hessians" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 256;
    var bank = try Bank.init(t.allocator, 11, 3, n, 24, 0);
    defer bank.deinit();
    var stats = Stats{};
    try factorBatch(t.allocator, bank.view(), bank.means, n, .{}, &stats, bank.ls);
    try t.expectEqual(@as(usize, 0), stats.fallbacks);
    for (bank.raw, bank.ls) |raw, got| {
        const want = try quantize.ldlFactor(t.allocator, raw, n);
        defer t.allocator.free(want);
        try t.expectEqual(want.len, got.len);
        const c = compare(got, want);
        try t.expect(c.frob_rel < bound_frob_small);
        try t.expect(c.max_abs < bound_max_small * c.max_ref);
    }
}

/// max |H - (I+L) D (I+L)^T| / max |H|, D the block diagonal that makes the factorization exact on the diagonal
/// blocks: D = T^-1 H T^-T read at the 16x16 diagonal blocks, in float64.
fn reconstructionResidual(allocator: std.mem.Allocator, h: []const f32, l: []const f32, n: usize) !f64 {
    // Strictly block-lower: every 16x16 diagonal block and upper-triangle entry of `l` must be 0.
    // Verified explicitly before cblas_dtrsm so BLAS Uplo=Lower, Diag=Unit cannot ignore upper entries.
    for (0..n) |r| for ((r / block) * block..n) |c| {
        if (l[r * n + c] != 0) return std.math.inf(f64);
    };
    const t_mat = try allocator.alloc(f64, n * n);
    defer allocator.free(t_mat);
    for (0..n) |r| for (0..n) |c| {
        t_mat[r * n + c] = @as(f64, l[r * n + c]) + if (r == c) @as(f64, 1) else 0;
    };
    const x = try allocator.alloc(f64, n * n);
    defer allocator.free(x);
    const z = try allocator.alloc(f64, n * n);
    defer allocator.free(z);
    if (comptime @import("builtin").os.tag == .macos) {
        const blas = struct {
            extern "c" fn cblas_dtrsm(order: c_int, side: c_int, uplo: c_int, transa: c_int, diag: c_int, m: c_int, n: c_int, alpha: f64, a: [*]const f64, lda: c_int, b: [*]f64, ldb: c_int) void;
            extern "c" fn cblas_dgemm(order: c_int, trans_a: c_int, trans_b: c_int, m: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, b: [*]const f64, ldb: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
        };
        for (x, h) |*dst, v| dst.* = v;
        blas.cblas_dtrsm(101, 141, 122, 111, 132, @intCast(n), @intCast(n), 1.0, t_mat.ptr, @intCast(n), x.ptr, @intCast(n));
        for (0..n) |r| for (0..n) |c| {
            z[r * n + c] = x[c * n + r];
        };
        blas.cblas_dtrsm(101, 141, 122, 111, 132, @intCast(n), @intCast(n), 1.0, t_mat.ptr, @intCast(n), z.ptr, @intCast(n));
        const td = try allocator.alloc(f64, n * n);
        defer allocator.free(td);
        @memset(td, 0);
        for (0..n) |r| for (0..n / block) |blk| for (0..block) |m| {
            const tv = t_mat[r * n + blk * block + m];
            if (tv == 0) continue;
            for (0..block) |c| td[r * n + blk * block + c] += tv * z[(blk * block + m) * n + blk * block + c];
        };
        const recon = x;
        blas.cblas_dgemm(101, 111, 112, @intCast(n), @intCast(n), @intCast(n), 1.0, td.ptr, @intCast(n), t_mat.ptr, @intCast(n), 0.0, recon.ptr, @intCast(n));
        var worst: f64 = 0;
        var scale: f64 = 0;
        for (recon, h) |acc, hv| {
            worst = @max(worst, @abs(acc - hv));
            scale = @max(scale, @abs(@as(f64, hv)));
        }
        return worst / scale;
    }
    for (0..n) |r| {
        for (0..n) |c| x[r * n + c] = h[r * n + c];
        for (0..(r / block) * block) |k| {
            const lv = t_mat[r * n + k];
            for (0..n) |c| x[r * n + c] -= lv * x[k * n + c];
        }
    }
    for (0..n) |r| {
        for (0..n) |c| z[r * n + c] = x[c * n + r];
        for (0..(r / block) * block) |k| {
            const lv = t_mat[r * n + k];
            for (0..n) |c| z[r * n + c] -= lv * z[k * n + c];
        }
    }
    const td = try allocator.alloc(f64, n * n);
    defer allocator.free(td);
    @memset(td, 0);
    for (0..n) |r| for (0..n / block) |blk| for (0..block) |m| {
        const tv = t_mat[r * n + blk * block + m];
        if (tv == 0) continue;
        for (0..block) |c| td[r * n + blk * block + c] += tv * z[(blk * block + m) * n + blk * block + c];
    };
    var worst: f64 = 0;
    var scale: f64 = 0;
    for (0..n) |r| for (0..n) |c| {
        var acc: f64 = 0;
        for (0..n) |m| acc += td[r * n + m] * t_mat[c * n + m];
        worst = @max(worst, @abs(acc - h[r * n + c]));
        scale = @max(scale, @abs(@as(f64, h[r * n + c])));
    };
    return worst / scale;
}

test "gpu_factor: the float32 factor reconstructs H as (I+L) D (I+L)^T" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 512;
    var bank = try Bank.init(t.allocator, 12, 2, n, 24, 0.5);
    defer bank.deinit();
    var stats = Stats{};
    try factorBatch(t.allocator, bank.view(), bank.means, n, .{}, &stats, bank.ls);
    for (bank.damped, bank.ls) |h, l| {
        const r = try reconstructionResidual(t.allocator, h, l, n);
        try t.expect(r < bound_recon);
    }
}

/// `h` with its first row and column cleared and a diagonal entry of `diag_scale` times the mean diagonal.
fn withBadPivot(h: []f32, n: usize, diag_scale: f32) void {
    var mean: f32 = 0;
    for (0..n) |i| mean += h[i * n + i];
    mean /= @floatFromInt(n);
    for (0..n) |i| {
        h[i] = 0;
        h[i * n] = 0;
    }
    h[0] = diag_scale * mean;
}

fn bankWithBadPivot(allocator: std.mem.Allocator, scale: f32) !Bank {
    const n = 64;
    var bank = try Bank.init(allocator, 21, 3, n, 8, 0);
    errdefer bank.deinit();
    withBadPivot(bank.raw[1], n, scale);
    @memcpy(bank.damped[1], bank.raw[1]);
    bank.means[1] = quantize.dampDiagonal(bank.damped[1], n);
    return bank;
}

test "gpu_factor: a failed float32 pivot is retried with the CPU path's bump and lands on its factor" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 64;
    var bank = try bankWithBadPivot(t.allocator, -0.1);
    defer bank.deinit();
    var stats = Stats{};
    try factorBatch(t.allocator, bank.view(), bank.means, n, .{}, &stats, bank.ls);
    try t.expectEqual(@as(usize, if (quantize.gScaleV2Enabled()) 3 else 2), stats.retries);
    try t.expectEqual(@as(usize, 0), stats.fallbacks);
    for (bank.raw, bank.ls) |raw, got| {
        const want = try quantize.ldlFactor(t.allocator, raw, n);
        defer t.allocator.free(want);
        const c = compare(got, want);
        try t.expect(c.frob_rel < bound_frob_small);
    }
}

test "gpu_factor: past the GPU retries a matrix falls back to the float64 factor, byte for byte" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 64;
    var bank = try bankWithBadPivot(t.allocator, -0.1);
    defer bank.deinit();
    var stats = Stats{};
    try factorBatch(t.allocator, bank.view(), bank.means, n, .{ .gpu_retries = 1 }, &stats, bank.ls);
    try t.expectEqual(@as(usize, 1), stats.retries);
    try t.expectEqual(@as(usize, 1), stats.fallbacks);
    // The fallback receives the already rounded FP32 damped matrix.
    const want = try quantize.ldlFactorDamped(t.allocator, bank.damped[1], n, bank.means[1]);
    defer t.allocator.free(want);
    try t.expectEqualSlices(f32, want, bank.ls[1]);
}

test "gpu_factor: a Hessian no bump repairs fails like the float64 path" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 64;
    var bank = try bankWithBadPivot(t.allocator, -1000);
    defer bank.deinit();
    var stats = Stats{};
    try expectError(error.HessianNotPositiveDefinite, factorBatch(t.allocator, bank.view(), bank.means, n, .{}, &stats, bank.ls));
    try expectError(error.HessianNotPositiveDefinite, quantize.ldlFactor(t.allocator, bank.raw[1], n));
    for (bank.ls) |l| try t.expectEqual(@as(usize, 0), l.len);
}

test "gpu_factor: the chunk size does not change a byte" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 128;
    var bank = try Bank.init(t.allocator, 31, 5, n, 16, 0);
    defer bank.deinit();
    var stats = Stats{};
    try factorBatch(t.allocator, bank.view(), bank.means, n, .{}, &stats, bank.ls);
    var small = try Bank.init(t.allocator, 31, 5, n, 16, 0);
    defer small.deinit();
    try factorBatch(t.allocator, small.view(), small.means, n, .{ .chunk_elems = 2 * n * n }, &stats, small.ls);
    for (bank.ls, small.ls) |a, b| try t.expectEqualSlices(f32, a, b);
}

test "gpu_factor: a pipeline limit below the launch size lowers the threadgroup and not a byte of the factor" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    // Test both the single-kernel path (n = 128) and the blocked SYRK path (n = 512).
    for ([_]usize{ 128, 512 }) |n| {
        const count: usize = if (n == 128) 4 else 2;
        var base = try Bank.init(t.allocator, 51, count, n, 16, 0);
        defer base.deinit();
        var stats = Stats{};
        try factorBatch(t.allocator, base.view(), base.means, n, .{}, &stats, base.ls);
        // 2048 is clamped directly against pipeline.max_threads; 384 and 256 exercise smaller threadgroups.
        for ([_]u32{ 2048, 384, 256 }) |cap| {
            var bank = try Bank.init(t.allocator, 51, count, n, 16, 0);
            defer bank.deinit();
            try factorBatch(t.allocator, bank.view(), bank.means, n, .{ .max_threads = cap }, &stats, bank.ls);
            try t.expectEqual(@as(usize, 0), stats.fallbacks);
            for (base.ls, bank.ls) |a, b| try t.expectEqualSlices(f32, a, b);
        }
    }
}

test "gpu_factor: shapes and geometry are refused by name" {
    const t = std.testing;
    var stats = Stats{};
    var one = [_][]f32{&.{}};
    const h: [400]f32 = @splat(0);
    const hs = [_][]const f32{&h};
    try expectError(error.GeometryUnsupported, factorBatch(t.allocator, &hs, &.{1}, 20, .{}, &stats, &one));
    try expectError(error.ShapeMismatch, factorBatch(t.allocator, &hs, &.{ 1, 1 }, 16, .{}, &stats, &one));
    try expectError(error.ShapeMismatch, factorBatch(t.allocator, &hs, &.{1}, 16, .{}, &stats, &one));
}

test "gpu_factor: a Flash-Next sized bank stays within the float32 bound of the float64 factor" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n = 2560;
    var bank = try Bank.init(t.allocator, 41, 2, n, 64, 0.5);
    defer bank.deinit();
    var stats = Stats{};
    try factorBatch(t.allocator, bank.view(), bank.means, n, .{}, &stats, bank.ls);
    try t.expectEqual(@as(usize, 0), stats.fallbacks);
    const pool = try pool_mod.Pool.init(t.allocator, @min(std.Thread.getCpuCount() catch 4, 8));
    defer pool.deinit();
    for (bank.raw, bank.ls) |raw, got| {
        const want = try quantize.ldlFactorOn(pool, t.allocator, raw, n);
        defer t.allocator.free(want);
        const c = compare(got, want);
        try t.expect(c.frob_rel < bound_frob_large);
        try t.expect(c.max_abs < bound_max_large * c.max_ref);
    }
}

test "metal_search_cpu: P1P2 GPU retry input follows doubled damping without accumulating prior attempts" {
    const saved = quantize.g_scale_v2_override;
    defer quantize.g_scale_v2_override = saved;
    quantize.g_scale_v2_override = true;
    const damped = [_]f32{ 1.025, 0.1, 0.1, 1.025 };
    var dst: [4]f32 = undefined;
    parallelCopyToUnified(&dst, &.{&damped}, &.{1.025}, &.{0}, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.1), dst[0], 1e-6);
    try std.testing.expectEqual(damped[2], dst[2]);
}
