//! EXL3 dense / trunk / multi-row metallib compilation units:
//!   - `trellis_rows_simd`: `project_rows` SIMD kernels + all 7 `rows_finish*` kernels
//!   - `trellis_gemm_nax`:  NAX prefill GEMMs (`gemm_nax[_tm|_ref|_i8]`, `trunk_dense_nax[_i8]`, `prefill_grid_transpose`)
//!   - `trellis_rows_nax`:  `project_rows` NAX kernels (`rows_nax`, `_dyn`, `_pend`, `_thru`, `_thru_counted*`)
const std = @import("std");
const custom = @import("metallib_custom.zig");
const common = @import("metallib_trellis_common.zig");
const trellis_mod = @import("sushi_trellis_sources");
const src_f16 = trellis_mod.kernels_source_f16;
const src_i8 = trellis_mod.kernels_source_i8;
const rg_kernels = trellis_mod.rate_groups_kernels;
const project_rows = trellis_mod.project_rows_source;
const trunk_gemm = trellis_mod.trunk_gemm;
const prefill_grid = trellis_mod.prefill_grid;
const stq_embed = trellis_mod.stq_embed;
const KernelSpec = custom.KernelSpec;
const InputSlot = custom.InputSlot;
const CtVal = custom.CtVal;

fn srcRows(comptime raw: []const u8, comptime kind: common.RowsSourceKind, comptime is_counted: bool, comptime fc_opts: common.RowsFcOpts) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            var tr = try common.transformRowsSource(a, raw, kind, is_counted);
            if (std.mem.eql(u8, raw, project_rows.ROWS_NAX_SOURCE) or
                std.mem.eql(u8, raw, project_rows.ROWS_NAX_PEND_SOURCE))
            {
                tr = try common.replaceOnceAlloc(a, tr, "constexpr uint SGS = 4u * uint(KPH);", "constexpr uint COL_GROUPS = ROW_CAP == 1 ? 8u : 4u;\nconstexpr uint SGS = COL_GROUPS * uint(KPH);");
                tr = try common.replaceOnceAlloc(a, tr, "constexpr uint TGT = 8u;", "constexpr uint TGT = 2u * COL_GROUPS;");
                tr = try common.replaceOnceAlloc(a, tr, "const uint col0 = sg & 3u;", "const uint col0 = sg % COL_GROUPS;");
                tr = try common.replaceOnceAlloc(a, tr, "const uint kslice = sg >> 2u;", "const uint kslice = sg / COL_GROUPS;");
                tr = try common.replaceOnceAlloc(a, tr, "const uint NBUF = ((PREP_F > PART_F ? PREP_F : PART_F) >= uint(ROWS) * uint(CHUNK)) ? 2u : 1u;\nalignas(16) threadgroup float tgm[PREP_F > PART_F ? PREP_F : PART_F];", std.fmt.comptimePrint("constexpr uint TGM_F_ = ROW_CAP == 1 ? {d}u : (PREP_F > PART_F ? PREP_F : PART_F);\nconst uint NBUF = (TGM_F_ >= uint(ROWS) * uint(CHUNK)) ? 2u : 1u;\nalignas(16) threadgroup float tgm[TGM_F_];", .{@divExact(trellis_mod.NAX_WIDE_CHUNK, 2)}));
                tr = try common.replaceOnceAlloc(a, tr, "threadgroup_barrier(mem_flags::mem_threadgroup);\nfor (uint h", "if constexpr (ROW_CAP != 1) { if (FOLD != 0 || KPARTS > 1u) threadgroup_barrier(mem_flags::mem_threadgroup); }\nfor (uint h");
            }
            if (std.mem.eql(u8, raw, project_rows.ROWS_NAX_DYN_SOURCE)) {
                // Only the fold and local K reduction reuse the preparation buffer.
                tr = try common.replaceOnceAlloc(a, tr, "threadgroup_barrier(mem_flags::mem_threadgroup);\nfor (uint h", "if (FOLD != 0 || KPARTS > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);\nfor (uint h");
            }
            tr = try common.transformRowsFcDtypes(a, tr, fc_opts);
            if (kind == .nax and !is_counted and !fc_opts.is_rope) {
                // Coalesce non-folded f32 partial stores across NAX_K32, KPH=1, and KPARTS>1 epilogues
                // into 16B float4 writes (`ODIM` and `ot0 * TILE` are multiples of 128, `origin.x` of 4).
                if (fc_opts.y_dt) |ydt| {
                    tr = try common.replaceOnceAlloc(a, tr,
                        \\          for (uint c = 0u; c < 4u; c++) {
                        \\            const uint col = col_k32 * 16u + uint(origin.x) + c;
                        \\            sushi_fc_st(y, (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[4u * h + c])), Y_DT);
                        \\          }
                    , try std.fmt.allocPrint(a,
                        \\          const uint col = col_k32 * 16u + uint(origin.x);
                        \\          const size_t off = (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col;
                        \\          if ({0s} == SUSHI_DT_F32) {{
                        \\            ((device float4 *)y)[off >> 2u] = float4(trellis_out(float(destination[4u * h])), trellis_out(float(destination[4u * h + 1u])), trellis_out(float(destination[4u * h + 2u])), trellis_out(float(destination[4u * h + 3u])));
                        \\          }} else {{
                        \\            for (uint c = 0u; c < 4u; c++) sushi_fc_st(y, off + c, trellis_out(float(destination[4u * h + c])), {0s});
                        \\          }}
                    , .{ydt}));
                    tr = try common.replaceOnceAlloc(a, tr,
                        \\          for (uint c = 0u; c < 4u; c++) {
                        \\            const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
                        \\            sushi_fc_st(y, (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[ct * 8u + 4u * h + c])), Y_DT);
                        \\          }
                    , try std.fmt.allocPrint(a,
                        \\          const uint col = col0 * 32u + ct * 16u + uint(origin.x);
                        \\          const size_t off = (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col;
                        \\          if ({0s} == SUSHI_DT_F32) {{
                        \\            ((device float4 *)y)[off >> 2u] = float4(trellis_out(float(destination[ct * 8u + 4u * h])), trellis_out(float(destination[ct * 8u + 4u * h + 1u])), trellis_out(float(destination[ct * 8u + 4u * h + 2u])), trellis_out(float(destination[ct * 8u + 4u * h + 3u])));
                        \\          }} else {{
                        \\            for (uint c = 0u; c < 4u; c++) sushi_fc_st(y, off + c, trellis_out(float(destination[ct * 8u + 4u * h + c])), {0s});
                        \\          }}
                    , .{ydt}));
                    tr = try common.replaceOnceAlloc(a, tr,
                        \\    for (uint i = lid; i < h_rows * 128u; i += SGS * 32u) {
                        \\      const uint r = i / 128u;
                        \\      const uint c = i - r * 128u;
                        \\      float sum = 0.0f;
                        \\      for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + (c ^ ((r & 3u) << 3u))];
                        \\      sushi_fc_st(y, (size_t)((r_base + r) * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, trellis_out(sum), Y_DT);
                        \\    }
                    , try std.fmt.allocPrint(a,
                        \\    for (uint iv = lid; iv < h_rows * 32u; iv += SGS * 32u) {{
                        \\      const uint r = iv >> 5u;
                        \\      const uint c = (iv & 31u) << 2u;
                        \\      float4 sum = 0.0f;
                        \\      for (uint k = 0u; k < KPARTS; k++) sum += *(const threadgroup float4 *)(tgm + (r * KPARTS + k) * 128u + (c ^ ((r & 3u) << 3u)));
                        \\      const size_t off = (size_t)((r_base + r) * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c;
                        \\      if ({0s} == SUSHI_DT_F32) {{
                        \\        ((device float4 *)y)[off >> 2u] = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));
                        \\      }} else {{
                        \\        for (uint j = 0u; j < 4u; j++) sushi_fc_st(y, off + j, trellis_out(sum[j]), {0s});
                        \\      }}
                        \\    }}
                    , .{ydt}));
                } else {
                    tr = try common.replaceOnceAlloc(a, tr,
                        \\          for (uint c = 0u; c < 4u; c++) {
                        \\            const uint col = col_k32 * 16u + uint(origin.x) + c;
                        \\            trellis_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[4u * h + c])));
                        \\          }
                    ,
                        \\          const uint col = col_k32 * 16u + uint(origin.x);
                        \\          const size_t off = (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col;
                        \\          ((device float4 *)y)[off >> 2u] = float4(trellis_out(float(destination[4u * h])), trellis_out(float(destination[4u * h + 1u])), trellis_out(float(destination[4u * h + 2u])), trellis_out(float(destination[4u * h + 3u])));
                    );
                    tr = try common.replaceOnceAlloc(a, tr,
                        \\          for (uint c = 0u; c < 4u; c++) {
                        \\            const uint col = col0 * 32u + ct * 16u + uint(origin.x) + c;
                        \\            trellis_store(y + (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col, trellis_out(float(destination[ct * 8u + 4u * h + c])));
                        \\          }
                    ,
                        \\          const uint col = col0 * 32u + ct * 16u + uint(origin.x);
                        \\          const size_t off = (size_t)(row * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + col;
                        \\          ((device float4 *)y)[off >> 2u] = float4(trellis_out(float(destination[ct * 8u + 4u * h])), trellis_out(float(destination[ct * 8u + 4u * h + 1u])), trellis_out(float(destination[ct * 8u + 4u * h + 2u])), trellis_out(float(destination[ct * 8u + 4u * h + 3u])));
                    );
                    tr = try common.replaceOnceAlloc(a, tr,
                        \\    for (uint i = lid; i < h_rows * 128u; i += SGS * 32u) {
                        \\      const uint r = i / 128u;
                        \\      const uint c = i - r * 128u;
                        \\      float sum = 0.0f;
                        \\      for (uint k = 0u; k < KPARTS; k++) sum += tgm[(r * KPARTS + k) * 128u + (c ^ ((r & 3u) << 3u))];
                        \\      trellis_store(y + (size_t)((r_base + r) * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c, trellis_out(sum));
                        \\    }
                    ,
                        \\    for (uint iv = lid; iv < h_rows * 32u; iv += SGS * 32u) {
                        \\      const uint r = iv >> 5u;
                        \\      const uint c = (iv & 31u) << 2u;
                        \\      float4 sum = 0.0f;
                        \\      for (uint k = 0u; k < KPARTS; k++) sum += *(const threadgroup float4 *)(tgm + (r * KPARTS + k) * 128u + (c ^ ((r & 3u) << 3u)));
                        \\      const size_t off = (size_t)((r_base + r) * uint(NSPLIT) + split) * uint(ODIM) + ot0 * TILE + c;
                        \\      ((device float4 *)y)[off >> 2u] = float4(trellis_out(sum.x), trellis_out(sum.y), trellis_out(sum.z), trellis_out(sum.w));
                        \\    }
                    );
                }
            }
            return common.fcSingleRateNhw(a, tr);
        }
    }.f;
}

const RowsFinishFcKind = enum { plain, rope, expand, rms, rms_thru, rms_ring, rms_ring_ip };

fn srcRowsFinishFc(comptime raw: []const u8, comptime kind: RowsFinishFcKind) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            var s = try common.fcCleanSource(a, raw);
            switch (kind) {
                .plain => {
                    s = try common.replaceOnceAlloc(a, s, "device OutT *yr = y + ", "const size_t yoff = ");
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "for (uint i = 0; i < 4; ++i) yr[i] = OutT(v[i] * psc * float(svh[g * uint(ODIM) + b + i]));",
                        "for (uint i = 0; i < 4; ++i) sushi_fc_st(y, yoff + i, v[i] * psc * float(svh[g * uint(ODIM) + b + i]), OutT_DT);",
                    );
                },
                .rope => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "for (uint i = 0; i < 4; ++i) v[i] = float(OutT(v[i] * psc * float(svh[b + i])));",
                        "for (uint i = 0; i < 4; ++i) v[i] = sushi_fc_round(v[i] * psc * float(svh[b + i]), OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s, "device OutT *yr = y + (size_t)r * uint(ODIM) + b;", "const size_t yoff = (size_t)r * uint(ODIM) + b;");
                    s = try common.replaceOnceAlloc(a, s, "for (uint i = 0; i < 4; ++i) yr[i] = OutT(v[i]);", "for (uint i = 0; i < 4; ++i) sushi_fc_st(y, yoff + i, v[i], OutT_DT);");
                },
                .expand => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "const float yv = float(OutT(v[q] * psc * float(svh[col])));",
                        "const float yv = sushi_fc_round(v[q] * psc * float(svh[col]), OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "for (uint j = 0u; j < uint(HC); j++) sv[j] = float(x[(row + j) * uint(ODIM) + col]);",
                        "for (uint j = 0u; j < uint(HC); j++) sv[j] = sushi_fc_ld(x, (row + j) * uint(ODIM) + col, OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "y[(row + i) * uint(ODIM) + col] = OutT(metal::fma(post[row + i], yv, acc));",
                        "sushi_fc_st(y, (row + i) * uint(ODIM) + col, metal::fma(post[row + i], yv, acc), OutT_DT);",
                    );
                },
                .rms => {
                    s = try common.replaceOnceAlloc(a, s,
                        \\const OutT o0 = OutT(v.x * psc * float(svh[b]));
                        \\const OutT o1 = OutT(v.y * psc * float(svh[b + 32u]));
                        \\const OutT o2 = OutT(v.z * psc * float(svh[b + 64u]));
                        \\const OutT o3 = OutT(v.w * psc * float(svh[b + 96u]));
                    ,
                        \\const float o0 = sushi_fc_round(v.x * psc * float(svh[b]), OutT_DT);
                        \\const float o1 = sushi_fc_round(v.y * psc * float(svh[b + 32u]), OutT_DT);
                        \\const float o2 = sushi_fc_round(v.z * psc * float(svh[b + 64u]), OutT_DT);
                        \\const float o3 = sushi_fc_round(v.w * psc * float(svh[b + 96u]), OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  device OutT *yr = y + trellis_seg_at(r, b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
                        \\  yr[0] = o0;
                        \\  yr[32] = o1;
                        \\  yr[64] = o2;
                        \\  yr[96] = o3;
                    ,
                        \\  const size_t yoff = trellis_seg_at(r, b, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
                        \\  sushi_fc_st(y, yoff, o0, OutT_DT);
                        \\  sushi_fc_st(y, yoff + 32u, o1, OutT_DT);
                        \\  sushi_fc_st(y, yoff + 64u, o2, OutT_DT);
                        \\  sushi_fc_st(y, yoff + 96u, o3, OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  device OutT *yr = y + trellis_seg_at(r, c0, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
                        \\  for (int i = 0; i < 4; i++) yr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);
                    ,
                        \\  const size_t yoff = trellis_seg_at(r, c0, uint(ROWS), uint(ODIM), uint(SB1), uint(SB2), uint(SB3));
                        \\  for (int i = 0; i < 4; i++) sushi_fc_st(y, yoff + uint(i), trellis_fc_mul_round(sushi_fc_ld(w, c0 + uint(i), OutT_DT), tx[i] * inv_mean[0], OutT_DT), OutT_DT);
                    );
                },
                .rms_thru => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "yr[i] = float(w[c0 + uint(i)]) * (tx[i] * inv_mean[0]);",
                        "yr[i] = sushi_fc_ld(w, c0 + uint(i), W_DT) * (tx[i] * inv_mean[0]);",
                    );
                },
                .rms_ring => {
                    s = try common.replaceOptAlloc(a, s, "sizeof(OutT)", "trellis_dt_bytes(OutT_DT)");
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "tx[i] = float(OutT(v[i] * psc * float(svh[b + i])));",
                        "tx[i] = sushi_fc_round(v[i] * psc * float(svh[b + i]), OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  device OutT *qr = qout + (size_t)r * uint(NORM) + c0;
                        \\  for (int i = 0; i < 4; i++) qr[i] = w[c0 + uint(i)] * OutT(tx[i] * inv_mean[0]);
                    ,
                        \\  const size_t qoff = (size_t)r * uint(NORM) + c0;
                        \\  for (int i = 0; i < 4; i++) sushi_fc_st(qout, qoff + uint(i), trellis_fc_mul_round(sushi_fc_ld(w, c0 + uint(i), OutT_DT), tx[i] * inv_mean[0], OutT_DT), OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "for (int i = 0; i < 4; i++) kv[i] = float(kw[kt * 4u + uint(i)] * OutT(tx[i] * inv));",
                        "for (int i = 0; i < 4; i++) kv[i] = trellis_fc_mul_round(sushi_fc_ld(kw, kt * 4u + uint(i), OutT_DT), tx[i] * inv, OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\      kv[i] = float(OutT(x1 * cs - x2 * sn));
                        \\      kv[i + 1] = float(OutT(x1 * sn + x2 * cs));
                    ,
                        \\      kv[i] = sushi_fc_round(x1 * cs - x2 * sn, OutT_DT);
                        \\      kv[i + 1] = sushi_fc_round(x1 * sn + x2 * cs, OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  device OutT *dst = rout + (size_t)(int(pos[r]) % cap) * uint(KV_D) + kt * 4u;
                        \\  for (int i = 0; i < 4; i++) dst[i] = OutT(kv[i]);
                    ,
                        \\  const size_t doff = (size_t)(int(pos[r]) % cap) * uint(KV_D) + kt * 4u;
                        \\  for (int i = 0; i < 4; i++) sushi_fc_st(rout, doff + uint(i), kv[i], OutT_DT);
                    );
                },
                .rms_ring_ip => {
                    s = try common.replaceOnceAlloc(
                        a,
                        s,
                        "tx[i] = float(OutT(v[i] * psc * sv[i]));",
                        "tx[i] = sushi_fc_round(v[i] * psc * sv[i], OutT_DT);",
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  const metal::vec<OutT, 4> wv = *(const device metal::vec<OutT, 4> *)(w + local_b);
                        \\  metal::vec<OutT, 4> ov;
                        \\  #pragma clang loop unroll(full)
                        \\  for (int i = 0; i < 4; ++i) ov[i] = wv[i] * OutT(tx[i] * inv);
                        \\  *(device metal::vec<OutT, 4> *)(qout + (size_t)r * uint(NORM) + local_b) = ov;
                    ,
                        \\  const float4 wv = sushi_fc_ld4(w, local_b, OutT_DT);
                        \\  float4 ov;
                        \\  #pragma clang loop unroll(full)
                        \\  for (int i = 0; i < 4; ++i) ov[i] = trellis_fc_mul_round(wv[i], tx[i] * inv, OutT_DT);
                        \\  sushi_fc_st4(qout, (size_t)r * uint(NORM) + local_b, ov, OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  const metal::vec<OutT, 4> kwv = *(const device metal::vec<OutT, 4> *)(kw + local_b);
                        \\  float4 kv;
                        \\  #pragma clang loop unroll(full)
                        \\  for (int i = 0; i < 4; ++i) kv[i] = float(kwv[i] * OutT(tx[i] * inv));
                    ,
                        \\  const float4 kwv = sushi_fc_ld4(kw, local_b, OutT_DT);
                        \\  float4 kv;
                        \\  #pragma clang loop unroll(full)
                        \\  for (int i = 0; i < 4; ++i) kv[i] = trellis_fc_mul_round(kwv[i], tx[i] * inv, OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\      kv.x = float(OutT(x1 * cs - x2 * sn));
                        \\      kv.y = float(OutT(x1 * sn + x2 * cs));
                    ,
                        \\      kv.x = sushi_fc_round(x1 * cs - x2 * sn, OutT_DT);
                        \\      kv.y = sushi_fc_round(x1 * sn + x2 * cs, OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\      kv.z = float(OutT(x1 * cs - x2 * sn));
                        \\      kv.w = float(OutT(x1 * sn + x2 * cs));
                    ,
                        \\      kv.z = sushi_fc_round(x1 * cs - x2 * sn, OutT_DT);
                        \\      kv.w = sushi_fc_round(x1 * sn + x2 * cs, OutT_DT);
                    );
                    s = try common.replaceOnceAlloc(a, s,
                        \\  *(device metal::vec<OutT, 4> *)(rout + (size_t)(p_row % cap) * uint(KV_D) + local_b) = metal::vec<OutT, 4>(OutT(kv.x), OutT(kv.y), OutT(kv.z), OutT(kv.w));
                    ,
                        \\  sushi_fc_st4(rout, (size_t)(p_row % cap) * uint(KV_D) + local_b, kv, OutT_DT);
                    );
                },
            }
            return s;
        }
    }.f;
}

fn srcDenseRow32I8Fc(a: std.mem.Allocator, _: usize) ![]const u8 {
    const clean = try common.fcCleanSource(a, src_i8.DENSE_ROW32_I8_FOLD_COLUMNS);
    const fc_y = try common.replaceTrellisStoreFc(a, clean, "Y_DT");
    return common.fcSingleRateNhw(a, fc_y);
}

pub const rows_finish_specs = [_]KernelSpec{
    .{
        .name = "sushi_trellis_rows_finish",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_SOURCE, .plain),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
    },
    .{
        .name = "sushi_trellis_rows_finish_thru",
        .header = common.ROWS_HELPERS_FC,
        .source = project_rows.ROWS_FINISH_THRU_SOURCE,
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
    },
    .{
        .name = "sushi_trellis_rows_finish_dyn",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_DYN_SOURCE, .plain),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
    },
    .{
        .name = "sushi_trellis_rows_finish_rms",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_RMS_SOURCE, .rms),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("w", common.par("OutT")), common.inSlot("eps", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
        .fc_filter = common.capRmsNorm,
    },
    .{
        .name = "sushi_trellis_rows_finish_rms_thru",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_RMS_THRU_SOURCE, .rms_thru),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("w", common.par("W")), common.inSlot("eps", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{ .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.float32} }, .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3") },
        .fc_filter = common.capRmsNorm,
    },
    .{
        .name = "sushi_trellis_rows_finish_rms_ring",
        .header = common.ROWS_RING_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_RMS_RING_SOURCE, .rms_ring),
        .inputs = &.{
            common.inSlot("part", common.fix(.float32)),
            common.inSlot("svh", common.fix(.float16)),
            common.inSlot("w", common.par("OutT")),
            common.inSlot("eps", common.fix(.float32)),
            common.inSlot("kw", common.par("OutT")),
            common.inSlot("freqs", common.fix(.float32)),
            common.inSlot("pos", common.fix(.int32)),
            common.inSlot("ring", common.par("OutT")),
        },
        .outputs = &.{ common.outSlot("qout", common.par("OutT")), common.outSlot("rout", common.par("OutT")) },
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("KV_D"), common.fcInt("RD"), common.fcInt("QAT") },
        .fc_filter = common.capRmsRing,
    },
    .{
        .name = "sushi_trellis_rows_finish_rms_ring_ip",
        .header = if (custom.is_codegen) common.ROWS_RING_HELPERS_FC else "",
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_RMS_RING_IP_SOURCE, .rms_ring_ip),
        .inputs = &.{
            common.inSlot("part", common.fix(.float32)),
            common.inSlot("svh", common.fix(.float16)),
            common.inSlot("w", common.par("OutT")),
            common.inSlot("eps", common.fix(.float32)),
            common.inSlot("kw", common.par("OutT")),
            common.inSlot("freqs", common.fix(.float32)),
            common.inSlot("pos", common.fix(.int32)),
        },
        .outputs = &.{ common.outSlot("qout", common.par("OutT")), common.outSlot("rout", common.par("OutT")) },
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("NORM"), common.fcInt("KV_D"), common.fcInt("RD"), common.fcInt("QAT"), common.fcInt("CAP") },
        .fc_filter = common.capRmsRing,
    },
    .{
        .name = "sushi_trellis_rows_finish_rope",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_ROPE_SOURCE, .rope),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("freqs", common.fix(.float32)), common.inSlot("pos", common.fix(.int32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("HD"), common.fcInt("RD") },
    },
    .{
        .name = "sushi_trellis_rows_finish_row_major",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_ROW_MAJOR_SOURCE, .plain),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("ROWS"), common.fcInt("NSPLIT"), common.fcInt("SB1"), common.fcInt("SB2"), common.fcInt("SB3"), common.fcInt("GRP") },
    },
    .{
        .name = "sushi_trellis_rows_finish_expand",
        .header = common.ROWS_HELPERS_FC,
        .source_fn = srcRowsFinishFc(project_rows.ROWS_FINISH_EXPAND_SOURCE, .expand),
        .inputs = &.{ common.inSlot("part", common.fix(.float32)), common.inSlot("svh", common.fix(.float16)), common.inSlot("x", common.par("OutT")), common.inSlot("post", common.fix(.float32)), common.inSlot("comb", common.fix(.float32)) },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{ .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats }, common.fcInt("ODIM"), common.fcInt("NSPLIT"), common.fcInt("HC") },
        .fc_filter = common.capExpandHc,
    },
};

/// Shared STQ embedding gather kernels (`src/trellis/stq_embed.zig`): one set of PSOs across all STQ archs.
pub const stq_embed_specs = [_]KernelSpec{
    .{
        .name = stq_embed.COLS_KERNEL_NAME,
        .source = stq_embed.COLS_SOURCE,
        .inputs = &.{
            common.inSlot("d", common.fix(.float16)),
            common.inSlot("had", common.fix(.float32)),
        },
        .outputs = &.{common.outSlot("x", common.fix(.float32))},
        .params = &.{common.fcInt("DIM")},
    },
    .{
        .name = stq_embed.ROWS_KERNEL_NAME,
        .source = stq_embed.ROWS_SOURCE,
        .inputs = &.{
            common.inSlot("x", common.fix(.float32)),
            common.inSlot("had", common.fix(.float32)),
            common.inSlot("suh", common.fix(.float16)),
            common.inSlot("svh", common.fix(.float16)),
            common.inSlot("sel", common.fix(.int32)),
        },
        .outputs = &.{common.outSlot("e", common.fix(.float32))},
        .params = &.{common.fcInt("DIM")},
    },
    .{
        .name = stq_embed.ROW_FROM_ID_KERNEL_NAME,
        .source = stq_embed.ROW_FROM_ID_SOURCE,
        .inputs = &.{
            common.inSlot("d", common.fix(.float16)),
            common.inSlot("suh", common.fix(.float16)),
            common.inSlot("svh", common.fix(.float16)),
            common.inSlot("id_arr", common.fix(.int32)),
        },
        .outputs = &.{common.outSlot("e", common.fix(.float32))},
        .params = &.{common.fcInt("DIM")},
    },
};

/// Filter for SIMD `project_rows`: only the 5 served `(ROW_CAP, TGRP, KPH)` geometries
/// `{(1,1,4), (4,2,4), (8,2,4), (4,4,2), (8,4,2)}`. Cross-param `(OutT, Y)` rules are checked in `resolveSingleRate`.
fn rowsSimdFilter(vals: []const CtVal) bool {
    // Variant order: [ROW_CAP, TGRP, KPH]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const tgrp = vals[n - 2].int;
    const kph = vals[n - 1].int;
    return (cap == 1 and tgrp == 1 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 2 and kph == 4) or
        ((cap == 4 or cap == 8) and tgrp == 4 and kph == 2);
}

fn rowsSimdPendFilter(vals: []const CtVal) bool {
    // Variant order: [ROW_CAP, TGRP, KPH]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const tgrp = vals[n - 2].int;
    const kph = vals[n - 1].int;
    if (cap == 4 and tgrp == 4 and kph == 4) return true;
    return rowsSimdFilter(vals);
}

fn rowsSimdThruFilter(vals: []const CtVal) bool {
    return rowsSimdFilter(vals);
}

fn rowsSimdCountedFilter(vals: []const CtVal) bool {
    return rowsSimdFilter(vals);
}

const rows_ins = [_]InputSlot{
    common.inSlot("x", common.par("OutT")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
};

const rows_rope_ins = [_]InputSlot{
    common.inSlot("x", common.par("OutT")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("freqs", common.fix(.float32)),
    common.inSlot("pos", common.fix(.int32)),
};

const rows_thru_ins = [_]InputSlot{
    common.inSlot("x", common.par("X")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
};

const rows_cnt_x_ins = [_]InputSlot{
    common.inSlot("x", common.par("X")),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
};

const rows_pend_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("xsvh", common.fix(.float16)),
};

const rows_cnt_rms_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("w", common.par("W")),
    common.inSlot("eps", common.fix(.float32)),
};

const rows_cnt_pair_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("suh", common.fix(.float16)),
    common.inSlot("svh", common.fix(.float16)),
    common.inSlot("trellis2", common.fix(.uint16)),
    common.inSlot("suh2", common.fix(.float16)),
    common.inSlot("svh2", common.fix(.float16)),
};

fn foldColumnRowsSpec(comptime original: KernelSpec) KernelSpec {
    var s = original;
    s.params = original.params ++ &[_]custom.ParamSpec{ common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) };
    s.fc_filter = if (original.fc_filter) |prev| struct {
        fn check(args: []const custom.RuntimeTarg) bool {
            return prev(args) and trunkDenseColumnsFit(args);
        }
    }.check else trunkDenseColumnsFit;
    s.source_fn = custom.codegenFn(struct {
        fn source(a: std.mem.Allocator, arg: usize) ![]const u8 {
            const body = try original.source_fn.?(a, arg);
            defer a.free(body);
            return common.replaceOnceAlloc(a, body, "const uint OT = uint(ODIM) / TILE;", project_rows.FOLD_COLUMN_ADDRESS);
        }
    }.source);
    return s;
}

fn foldColumnRowsSpecs(comptime list: []const KernelSpec, comptime bases: []const []const u8) [list.len]KernelSpec {
    var result: [list.len]KernelSpec = undefined;
    var n = 0;
    for (list, 0..) |s, idx| {
        var matched = false;
        inline for (bases) |base| {
            if (std.mem.eql(u8, s.name, base)) matched = true;
        }
        if (matched) {
            result[idx] = foldColumnRowsSpec(s);
            n += 1;
        } else {
            result[idx] = s;
        }
    }
    if (n != bases.len) @compileError("missing EXL3 projection kernel");
    return result;
}

pub const rows_simd_specs = foldColumnRowsSpecs(&rows_simd_base, &.{"sushi_trellis_rows"});
const rows_simd_base = [_]KernelSpec{
    .{
        .name = "sushi_trellis_rows",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_SOURCE, .simd, false, .{ .x_dt = "OutT_DT", .y_dt = "Y_DT", .out_dt = "OutT_DT" }),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdFilter,
    },
    .{
        .name = "sushi_trellis_rows_pend",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_PEND_SOURCE, .simd, false, .{ .y_dt = "Y_DT", .out_dt = "OutT_DT", .xt_dt = "XT_DT" }),
        .inputs = &rows_pend_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("XSPLIT"),
            common.fcInt("XODIM"),
        },
        .filter = rowsSimdPendFilter,
    },
    .{
        .name = "sushi_trellis_rows_thru",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_simd,
        .source_fn = srcRows(project_rows.ROWS_THRU_SOURCE, .simd, false, .{ .x_dt = "X_DT" }),
        .inputs = &rows_thru_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdThruFilter,
    },
    .{
        .name = "sushi_trellis_rows_thru_counted",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_simd_cnt,
        .source_fn = srcRows(project_rows.ROWS_THRU_COUNTED_SOURCE, .simd, true, .{ .x_dt = "X_DT", .out_dt = "OutT_DT", .fin_dt = "FIN_DT" }),
        .inputs = &rows_cnt_x_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.par("FIN")), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "FIN", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdCountedFilter,
    },
    .{
        .name = "sushi_trellis_rows_thru_counted_rms",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_simd_cnt,
        .source_fn = srcRows(project_rows.ROWS_THRU_COUNTED_RMS_SOURCE, .simd, true, .{ .w_dt = "W_DT" }),
        .inputs = &rows_cnt_rms_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdCountedFilter,
    },
    .{
        .name = "sushi_trellis_rows_thru_counted_pair",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_simd_cnt,
        .source_fn = srcRows(project_rows.ROWS_THRU_COUNTED_PAIR_SOURCE, .simd, true, .{}),
        .inputs = &rows_cnt_pair_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "TGRP", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 2, 4 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsSimdCountedFilter,
    },
    // Pure-SIMD `simdgroup_matrix<half,8,8>` dense multi-row kernels (1..16 rows, TGRP=4, KPH=1)
    .{
        .name = "sushi_trellis_rows_smat",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_SOURCE, .smat, false, .{ .x_dt = "OutT_DT", .y_dt = "Y_DT", .out_dt = "OutT_DT" }),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
    },
    .{
        .name = "sushi_trellis_rows_smat_dyn",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_DYN_SOURCE, .smat, false, .{ .x_dt = "OutT_DT", .y_dt = "Y_DT", .out_dt = "OutT_DT" }),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.bf_f16 },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
    },
    .{
        .name = "sushi_trellis_rows_smat_pend",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_PEND_SOURCE, .smat, false, .{ .y_dt = "Y_DT" }),
        .inputs = &rows_pend_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "XT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("XSPLIT"),
            common.fcInt("XODIM"),
        },
    },
    .{
        .name = "sushi_trellis_rows_smat_thru",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_smat,
        .source_fn = srcRows(project_rows.ROWS_SMAT_THRU_SOURCE, .smat, false, .{ .x_dt = "X_DT" }),
        .inputs = &rows_thru_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{16} },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
    },
    .{
        .name = "sushi_trellis_rows_smat_thru_counted",
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_smat_cnt,
        .source_fn = srcRows(project_rows.ROWS_SMAT_THRU_COUNTED_SOURCE, .smat, true, .{ .out_dt = "OutT_DT", .fin_dt = "OutT_DT" }),
        .inputs = &rows_cnt_x_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.par("OutT")), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "X", .kind = .io_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{4} },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{1} },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
    },
};

const dense_nax_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM") });
const dense_columns_p = dense_nax_p ++ [_]custom.ParamSpec{ common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) };

fn trunkDenseColumnsFit(args: []const custom.RuntimeTarg) bool {
    const stride_opt = common.findIntTarg(args, "OT_STRIDE");
    const lo_opt = common.findIntTarg(args, "OT_LO");
    if (stride_opt == null and lo_opt == null) return true;
    const stride = stride_opt orelse return false;
    const lo = lo_opt orelse return false;
    if (stride == 0 and lo == 0) return true;
    const out = common.findIntTarg(args, "ODIM") orelse return false;
    return out > 0 and @rem(out, 32) == 0 and stride >= @divExact(out, 16) and lo >= 0 and lo <= stride - @divExact(out, 16);
}

const gemm_i8_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.int8)),
    common.inSlot("xs", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.idxSlot("eids"),
    common.inSlot("wstarts", common.fix(.uint32)),
    common.inSlot("wnlive", common.fix(.uint32)),
};

const gemm_sorted_i8_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("WIN"), common.fcInt("INV_SW_H") });

const dense_nax_i8_p = common.nhwParams(&.{ common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("INV_SW_H") });

const dense_row32_i8_ins = [_]InputSlot{
    common.inSlot("x", common.fix(.int8)),
    common.inSlot("xs", common.fix(.float32)),
    common.inSlot("trellis", common.fix(.uint16)),
    common.inSlot("svh", common.fix(.float16)),
};

const dense_row32_i8_p = [_]custom.ParamSpec{
    .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
    common.fcInt("NHW"),
    common.fcInt("IDIM"),
    common.fcInt("ODIM"),
    common.fcInt("ROWS"),
    common.fcInt("GROUPS"),
    common.fcInt("NSPLIT"),
    common.fcInt("FOLD"),
    common.fcInt("INV_SW_H"),
};

const gemm_resident_p = [_]custom.ParamSpec{
    common.fcIntDefault("IT_STRIDE", 0),
    common.fcIntDefault("OT_STRIDE", 0),
    common.fcIntDefault("IT_LO", 0),
    common.fcIntDefault("OT_LO", 0),
};

const gemm_sorted_folded_p = common.gemm_sorted_p ++ gemm_resident_p;
const gemm_sorted_i8_folded_p = gemm_sorted_i8_p ++ gemm_resident_p;
const dense_nax_i8_folded_p = dense_nax_i8_p ++ [_]custom.ParamSpec{ common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) };
const dense_row32_i8_folded_p = dense_row32_i8_p ++ [_]custom.ParamSpec{ common.fcIntDefault("OT_STRIDE", 0), common.fcIntDefault("OT_LO", 0) };

pub const dense_i8_nax_static_specs = [_]KernelSpec{
    .{
        .name = "sushi_trellis_dense_i8_gemm",
        .nax = true,
        .header = if (custom.is_codegen) src_i8.GEMM_NAX_I8_HEADER else "",
        .source_fn = common.srcClean(src_i8.GEMM_NAX_I8_FAST_SOURCE),
        .inputs = &.{
            common.inSlot("x", common.fix(.int8)),
            common.inSlot("xs", common.fix(.float32)),
            common.inSlot("w", common.fix(.int8)),
        },
        .outputs = &.{common.outSlot("y", common.fix(.float16))},
        .params = &.{ common.fcInt("IDIM"), common.fcInt("ODIM"), common.fcInt("INV_SW_H"), common.fcIntDefault("ROWS_X", 0) },
    },
    .{
        .name = "sushi_trellis_dense_i8_gemm_fused",
        .nax = true,
        .header = if (custom.is_codegen) src_i8.GEMM_NAX_I8_HEADER else "",
        .source_fn = common.srcClean(src_i8.GEMM_NAX_I8_FAST_FUSED_SOURCE),
        .inputs = &.{
            common.inSlot("x", common.fix(.int8)),
            common.inSlot("xs", common.fix(.float32)),
            common.inSlot("w", common.fix(.int8)),
            common.inSlot("svh", common.fix(.float16)),
        },
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &common.floats },
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("INV_SW_H"),
            common.fcIntDefault("ROW_MAJOR_OUT", 0),
            common.fcIntDefault("ROWS_X", 0),
        },
    },
};

pub const gemm_nax_specs =
    common.codecSpec("sushi_trellis_k4_gemm_nax", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(src_f16.GEMM_NAX_SOURCE, false)), &common.gemm_ins, &common.gemm_outs, &gemm_sorted_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_tm", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(src_f16.GEMM_NAX_TM_SOURCE, true)), &common.gemm_ins, &common.gemm_outs, &gemm_sorted_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_kpar", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(src_f16.GEMM_NAX_KPAR_SOURCE, false)), &common.gemm_ins, &common.gemm_outs, &gemm_sorted_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_kpar_tm", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(src_f16.GEMM_NAX_KPAR_TM_SOURCE, true)), &common.gemm_ins, &common.gemm_outs, &gemm_sorted_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_i8", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(src_i8.GEMM_NAX_I8_SOURCE, false)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_i8_tm", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(src_i8.GEMM_NAX_I8_TM_SOURCE, true)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_i8_bn64", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(trellis_mod.moe_i8.MOE_GEMM_I8_BN64_PACK_SOURCE, false)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_i8_tm_bn64", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(trellis_mod.moe_i8.MOE_GEMM_I8_BN64_TM_SOURCE, true)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_i8_tm_bn64_4sg", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(rg_kernels.MOE_GEMM_I8_BN64_SOURCE, true)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_moe_i8_bm32", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(trellis_mod.moe_i8.MOE_GEMM_I8_BM32_PACK_SOURCE, false)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_moe_i8_bm32_tm", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(trellis_mod.moe_i8.MOE_GEMM_I8_BM32_TM_SOURCE, true)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_moe_i8_bn128", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(trellis_mod.moe_i8.MOE_GEMM_I8_BN128_PACK_SOURCE, false)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_moe_i8_bn128_tm", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.foldResidentGemm(trellis_mod.moe_i8.MOE_GEMM_I8_BN128_TM_SOURCE, true)), &gemm_i8_ins, &common.gemm_outs, &gemm_sorted_i8_folded_p) ++
    common.codecSpec("sushi_trellis_dense_nax_i8", true, common.hdr_codec_nax, common.srcSingleClean(src_i8.DENSE_I8_FOLD_COLUMNS), &.{ common.inSlot("x", common.fix(.int8)), common.inSlot("xs", common.fix(.float32)), common.inSlot("trellis", common.fix(.uint16)) }, &common.gemm_outs, &dense_nax_i8_folded_p) ++
    common.codecSpec("sushi_trellis_dense_i8_decode", true, common.hdr_codec_nax, common.srcSingleClean(src_i8.DENSE_I8_DECODE_SOURCE), &.{common.inSlot("trellis", common.fix(.uint16))}, &.{common.outSlot("y", common.fix(.int8))}, &dense_nax_i8_folded_p) ++
    dense_i8_nax_static_specs ++
    common.codecSpec("sushi_trellis_dense_row32_i8", true, common.hdr_codec_rows_nax, custom.codegenFn(srcDenseRow32I8Fc), &dense_row32_i8_ins, &.{common.outSlot("y", common.par("Y"))}, &dense_row32_i8_folded_p) ++
    common.codecSpec("sushi_trellis_k4_gemm_nax_ref", true, common.hdr_codec_nax, common.srcSingleClean(src_f16.GEMM_NAX_REFERENCE_SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p) ++
    common.codecSpecFiltered("sushi_trellis_trunk_dense_nax", true, common.hdr_codec_nax, common.srcSingleClean(trunk_gemm.DENSE_FOLD_COLUMNS_SOURCE), &.{common.inSlot("trellis", common.fix(.uint16))}, &.{common.outSlot("y", common.fix(.float16))}, &dense_columns_p, trunkDenseColumnsFit) ++
    common.codecSpec("sushi_prefill_grid_transpose", true, common.hdr_codec_nax, common.srcSingleClean(prefill_grid.SOURCE), &common.gemm_ins, &common.gemm_outs, &common.gemm_sorted_p);

fn rowsNaxFilter(vals: []const CtVal) bool {
    // Variant order: [ROW_CAP, KPH, UNR]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const kph = vals[n - 2].int;
    const unr = vals[n - 1].int;
    if (cap == 1) return kph == 1 and unr == 2;
    if (kph == 1) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxDynFilter(vals: []const CtVal) bool {
    // Variant order: [ROW_CAP, KPH, UNR]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const kph = vals[n - 2].int;
    const unr = vals[n - 1].int;
    if (unr != 2) return false;
    if (kph == 1) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxPendFilter(vals: []const CtVal) bool {
    // Variant order: [ROW_CAP, KPH, UNR]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const kph = vals[n - 2].int;
    const unr = vals[n - 1].int;
    if (unr != 2) return false;
    if (cap == 1) return kph == 1;
    if (kph == 1) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxThruFilter(vals: []const CtVal) bool {
    // Variant order: [(OutT)?, ROW_CAP, KPH, UNR]
    const n = vals.len;
    const cap = vals[n - 3].int;
    const kph = vals[n - 2].int;
    const unr = vals[n - 1].int;
    if (unr == 1 and kph != 1) return false;
    if (kph == 1) return cap == 16;
    return cap == 8 or cap == 16;
}

fn rowsNaxCountedFilter(vals: []const CtVal) bool {
    // Variant order: [(OutT)?, ROW_CAP, KPH, UNR]
    const n = vals.len;
    const unr = vals[n - 1].int;
    return unr == 2;
}

pub const rows_nax_specs = foldColumnRowsSpecs(&rows_nax_base, &.{ "sushi_trellis_rows_nax", "sushi_trellis_rows_nax_rope" });
const rows_nax_base = [_]KernelSpec{
    .{
        .name = "sushi_trellis_rows_nax",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_SOURCE, .nax, false, .{ .x_dt = "OutT_DT", .y_dt = "Y_DT", .out_dt = "OutT_DT" }),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_rope",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_ROPE_SOURCE, .nax, false, .{ .x_dt = "OutT_DT", .y_dt = "OutT_DT", .out_dt = "OutT_DT", .is_rope = true }),
        .inputs = &rows_rope_ins,
        .outputs = &.{common.outSlot("y", common.par("OutT"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("HD"),
            common.fcInt("RD"),
        },
        .filter = rowsNaxThruFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_dyn",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_DYN_SOURCE, .nax, false, .{ .x_dt = "OutT_DT", .y_dt = "Y_DT", .out_dt = "OutT_DT" }),
        .inputs = &rows_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.bf_f16 },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxDynFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_pend",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_PEND_SOURCE, .nax, false, .{ .y_dt = "Y_DT", .out_dt = "OutT_DT", .xt_dt = "XT_DT" }),
        .inputs = &rows_pend_ins,
        .outputs = &.{common.outSlot("y", common.par("Y"))},
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "XT", .kind = .fc_dtype, .dtypes = &common.floats },
            .{ .name = "Y", .kind = .fc_io_dtype, .dtypes = &common.floats },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
            common.fcInt("XSPLIT"),
            common.fcInt("XODIM"),
        },
        .filter = rowsNaxPendFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_thru",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_SOURCE, .nax, false, .{ .x_dt = "X_DT" }),
        .inputs = &rows_thru_ins,
        .outputs = &.{common.outSlot("y", common.fix(.float32))},
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 8, 16 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxThruFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_thru_counted",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax_cnt,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_COUNTED_SOURCE, .nax, true, .{ .x_dt = "X_DT", .out_dt = "OutT_DT", .fin_dt = "FIN_DT" }),
        .inputs = &rows_cnt_x_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.par("FIN")), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .fc_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "X", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "FIN", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxCountedFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_thru_counted_rms",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax_cnt,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_COUNTED_RMS_SOURCE, .nax, true, .{ .w_dt = "W_DT" }),
        .inputs = &rows_cnt_rms_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "W", .kind = .fc_io_dtype, .dtypes = &common.bf_f32 },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 1, 4, 8 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxCountedFilter,
    },
    .{
        .name = "sushi_trellis_rows_nax_thru_counted_pair",
        .nax = true,
        .header_fn = custom.codegenFn(common.trellisHeaderFn),
        .source_arg = common.hdr_codec_rows_nax_cnt,
        .source_fn = srcRows(project_rows.ROWS_NAX_THRU_COUNTED_PAIR_SOURCE, .nax, true, .{}),
        .inputs = &rows_cnt_pair_ins,
        .outputs = &.{ common.outSlot("y", common.fix(.float32)), common.outSlot("fin", common.fix(.float32)), common.outSlot("ctr", common.fix(.uint32)) },
        .params = &.{
            .{ .name = "OutT", .kind = .ct_dtype, .dtypes = &.{.bfloat16} },
            .{ .name = "ROW_CAP", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "KPH", .kind = .ct_int, .ints = &.{ 1, 2, 4 } },
            .{ .name = "UNR", .kind = .ct_int, .ints = &.{ 1, 2 } },
            common.fcInt("NHW"),
            common.fcInt("IDIM"),
            common.fcInt("ODIM"),
            common.fcInt("ROWS"),
            common.fcInt("GROUPS"),
            common.ign("TGRP"),
            common.fcInt("NSPLIT"),
            common.fcInt("CHUNK"),
            common.fcInt("FOLD"),
            common.fcInt("R32"),
            common.fcInt("SW"),
            common.fcInt("SB1"),
            common.fcInt("SB2"),
            common.fcInt("SB3"),
        },
        .filter = rowsNaxCountedFilter,
    },
};
