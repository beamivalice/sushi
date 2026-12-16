#if QSA_PACKED
// Sparse QSA for bf16 D=256, GQA12, on G17.
// Two bf16 terms retain enough softmax precision under relaxed NAX MMA.
// D and block IDs are contiguous; KV rows are aligned for uint4 loads.
using namespace mlx::steel;
// Two simdgroups split D=256 (warp*128) and share exchange[2][16][32] (lane stride-1); one 32-key tile per KV pass.
static_assert(NSG == 2 && BK == 32, "sushi_qsa_nax_precise is written for 2 simdgroups and BK 32");
constexpr int BD = 256, LD = 264, TDH = 8, TK = BK / 16;
#ifdef QSA_SLAB
const int qL=q_shape[2], kL=meta[0], Hq=q_shape[1], Hk=meta[10];
const int n_slabs=meta[1], page_bytes=meta[2], blk_bytes=meta[3];
const int off_kq=meta[4], off_ks=meta[5], off_kb=meta[6];
const int off_vq=meta[7], off_vs=meta[8], off_vb=meta[9];
const ulong q_row_bytes=ulong((BD*BITS)/8);
const ulong s_row_bytes=ulong((BD/GS)*2);
#else
const int qL=q_shape[2], kL=k_shape[2], Hq=q_shape[1], Hk=k_shape[1];
#endif
const int gqa=Hq/Hk, KB=blocks_shape[2];
const int s=threadgroup_position_in_grid.x;
const int hk=threadgroup_position_in_grid.y;
const int bb=threadgroup_position_in_grid.z;
const ushort warp=simdgroup_index_in_threadgroup;
const ushort lane=thread_index_in_simdgroup;
const int tid=thread_index_in_threadgroup;
const int p=kL-qL+s, complete=(p+1)/RATIO;
const int sel_blks=min(complete,KB), sel_len=sel_blks*RATIO, tail_start=complete*RATIO;
const int L=sel_len+p+1-tail_start;
const device int* blk=blocks+(long)bb*blocks_strides[0]+(long)s*blocks_strides[1];
#ifdef QSA_SLAB
const int s_tail_phys=tail_phys[s];
#elif QSA_PACKED
// k/v are the cache's packed affine words; ksc/kbi/vsc/vbi its per-group scales and biases.
const device uint32_t* Kp=k+bb*k_strides[0]+hk*k_strides[1];
const device uint32_t* Vp=v+bb*v_strides[0]+hk*v_strides[1];
const device T* Kscp=ksc+bb*ksc_strides[0]+hk*ksc_strides[1];
const device T* Kbip=kbi+bb*kbi_strides[0]+hk*kbi_strides[1];
const device T* Vscp=vsc+bb*vsc_strides[0]+hk*vsc_strides[1];
const device T* Vbip=vbi+bb*vbi_strides[0]+hk*vbi_strides[1];
#else
const device T* Kp=k+bb*k_strides[0]+hk*k_strides[1];
const device T* Vp=v+bb*v_strides[0]+hk*v_strides[1];
#endif
const device T* Qp=q+bb*q_strides[0]+(long)(hk*gqa)*q_strides[1]+(long)s*q_strides[2]+warp*128;
threadgroup T KV[BK*LD];
threadgroup float exchange[2][16][32];
using ST=NAXTile<float,1,TK>;
using OT=NAXTile<float,1,TDH>;
OT O; O.clear();
NAXTile<T,1,1> Q[TDH];
STEEL_PRAGMA_UNROLL
for (short d=0;d<TDH;++d) Q[d].load_rows(Qp+d*16, int(q_strides[1]), short(gqa));
const short2 coord=BaseNAXFrag::get_coord();
float2 max_score=float2(-3e38f),sum_score=float2(0.0f);
const float scale=scl[0]*1.44269504088896340736f;
for(int t0=0;t0<L;t0+=BK) {
  const int rows=min(BK,L-t0);
#ifdef QSA_SLAB
  const bool USE_SHUFFLE = (BK % RATIO == 0) && ((BK / RATIO) <= 32);
  const int NBLK = USE_SHUFFLE ? (BK / RATIO) : 1;
  int lane_pb = -1;
  bool lane_is_tail = false;
  if (USE_SHUFFLE) {
    const int b0 = t0 / RATIO;
    if (lane < NBLK) {
      const int bi = b0 + int(lane);
      if (bi * RATIO < L) {
        lane_is_tail = (bi >= sel_blks);
        const int pb_raw = lane_is_tail ? s_tail_phys : blk[bi];
        if (pb_raw >= 0 && (uint(pb_raw) >> 4) < uint(n_slabs)) {
          lane_pb = pb_raw;
        }
      }
    }
  }
  const bool all_slab = USE_SHUFFLE && !metal::simd_any(lane_is_tail);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(int i=tid;i<BK*32;i+=64) {
    int r=i>>5,c=i&31; uint4 value=uint4(0);
#ifdef QSA_SLAB
    if (USE_SHUFFLE) {
      const int lb = r / RATIO;
      const int pb = metal::simd_shuffle(lane_pb, ushort(lb));
      if (r < rows && pb >= 0) {
        const int in_blk = all_slab ? (r - lb * RATIO) : ((t0 + r < sel_len) ? (r - lb * RATIO) : (t0 + r - sel_len));
        const ulong bbase = sushi_qsa_slab_blk_base(pb, page_bytes, blk_bytes);
        const ulong ridx = ulong(hk * RATIO + in_blk);
        const device uint32_t* kq_p = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * q_row_bytes);
        const device T* ks_p = (const device T*)(slab + bbase + ulong(off_ks) + ridx * s_row_bytes);
        const device T* kb_p = (const device T*)(slab + bbase + ulong(off_kb) + ridx * s_row_bytes);
        value = sushi_qsa_unpack8<T>(kq_p, ks_p, kb_p, c, BITS, GS);
      }
    } else if (r < rows) {
      const int vi = t0 + r;
      const int bi = vi / RATIO;
      const int pb = (vi < sel_len) ? blk[bi] : s_tail_phys;
      const int in_blk = (vi < sel_len) ? (vi - bi * RATIO) : (vi - sel_len);
      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        const ulong bbase = sushi_qsa_slab_blk_base(pb, page_bytes, blk_bytes);
        const ulong ridx = ulong(hk * RATIO + in_blk);
        const device uint32_t* kq_p = (const device uint32_t*)(slab + bbase + ulong(off_kq) + ridx * q_row_bytes);
        const device T* ks_p = (const device T*)(slab + bbase + ulong(off_ks) + ridx * s_row_bytes);
        const device T* kb_p = (const device T*)(slab + bbase + ulong(off_kb) + ridx * s_row_bytes);
        value = sushi_qsa_unpack8<T>(kq_p, ks_p, kb_p, c, BITS, GS);
      }
    }
#else
    if(r<rows) {
      int pos=sushi_qsa_pos(blk,t0+r,sel_len,tail_start,RATIO);
#if QSA_PACKED
      value=sushi_qsa_unpack8<T>(Kp+(long)pos*k_strides[2],Kscp+(long)pos*ksc_strides[2],Kbip+(long)pos*kbi_strides[2],c,BITS,GS);
#else
      value=*((const device uint4*)(Kp+(long)pos*k_strides[2])+c);
#endif
    }
#endif
    *((threadgroup uint4*)(KV+r*LD)+c)=value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ST S; S.clear();
  STEEL_PRAGMA_UNROLL
  for(short ik=0;ik<TK;ik+=2) {
    STEEL_PRAGMA_UNROLL
    for(short d=0;d<TDH;++d) {
      NAXTile<T,2,1> K;
      K.template load<T,LD,1>(KV+ik*16*LD+warp*128+d*16);
      BaseNAXFrag::mma(S.frag_at(0,ik),S.frag_at(0,ik+1),Q[d].frag_at(0,0),
        metal::false_type{},K.frag_at(0,0),K.frag_at(1,0),metal::true_type{});
    }
    STEEL_PRAGMA_UNROLL
    for(short i=0;i<8;++i) {
      exchange[warp][i][lane]=S.frag_at(0,ik)[i];
      exchange[warp][8+i][lane]=S.frag_at(0,ik+1)[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for(short i=0;i<8;++i) {
      S.frag_at(0,ik)[i]+=exchange[1-warp][i][lane];
      S.frag_at(0,ik+1)[i]+=exchange[1-warp][8+i][lane];
    }
    if (ik + 2 < TK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  STEEL_PRAGMA_UNROLL
  for(short ik=0;ik<TK;++ik) {
    STEEL_PRAGMA_UNROLL
    for(short i=0;i<8;++i) {
      S.frag_at(0,ik)[i]*=scale;
      if(ik*16+coord.x+(i%4)>=rows) S.frag_at(0,ik)[i]=-INFINITY;
    }
  }
  float2 new_max=max_score;
  S.template row_reduce<QsaMax>(new_max);
  S.template row_bin_op<QsaExpSub>(new_max);
  float2 factor=metal::exp2(max_score-new_max);
  max_score=new_max;
  sum_score*=factor;
  S.template row_reduce<QsaSum>(sum_score);
  O.template row_bin_op<QsaMul>(factor);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(int i=tid;i<BK*32;i+=64) {
    int r=i>>5,c=i&31; uint4 value=uint4(0);
#ifdef QSA_SLAB
    if (USE_SHUFFLE) {
      const int lb = r / RATIO;
      const int pb = metal::simd_shuffle(lane_pb, ushort(lb));
      if (r < rows && pb >= 0) {
        const int in_blk = all_slab ? (r - lb * RATIO) : ((t0 + r < sel_len) ? (r - lb * RATIO) : (t0 + r - sel_len));
        const ulong bbase = sushi_qsa_slab_blk_base(pb, page_bytes, blk_bytes);
        const ulong ridx = ulong(hk * RATIO + in_blk);
        const device uint32_t* vq_p = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * q_row_bytes);
        const device T* vs_p = (const device T*)(slab + bbase + ulong(off_vs) + ridx * s_row_bytes);
        const device T* vb_p = (const device T*)(slab + bbase + ulong(off_vb) + ridx * s_row_bytes);
        value = sushi_qsa_unpack8<T>(vq_p, vs_p, vb_p, c, BITS, GS);
      }
    } else if (r < rows) {
      const int vi = t0 + r;
      const int bi = vi / RATIO;
      const int pb = (vi < sel_len) ? blk[bi] : s_tail_phys;
      const int in_blk = (vi < sel_len) ? (vi - bi * RATIO) : (vi - sel_len);
      if (pb >= 0 && (uint(pb) >> 4) < uint(n_slabs)) {
        const ulong bbase = sushi_qsa_slab_blk_base(pb, page_bytes, blk_bytes);
        const ulong ridx = ulong(hk * RATIO + in_blk);
        const device uint32_t* vq_p = (const device uint32_t*)(slab + bbase + ulong(off_vq) + ridx * q_row_bytes);
        const device T* vs_p = (const device T*)(slab + bbase + ulong(off_vs) + ridx * s_row_bytes);
        const device T* vb_p = (const device T*)(slab + bbase + ulong(off_vb) + ridx * s_row_bytes);
        value = sushi_qsa_unpack8<T>(vq_p, vs_p, vb_p, c, BITS, GS);
      }
    }
#else
    if(r<rows) {
      int pos=sushi_qsa_pos(blk,t0+r,sel_len,tail_start,RATIO);
#if QSA_PACKED
      value=sushi_qsa_unpack8<T>(Vp+(long)pos*v_strides[2],Vscp+(long)pos*vsc_strides[2],Vbip+(long)pos*vbi_strides[2],c,BITS,GS);
#else
      value=*((const device uint4*)(Vp+(long)pos*v_strides[2])+c);
#endif
    }
#endif
    *((threadgroup uint4*)(KV+r*LD)+c)=value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_UNROLL
  for(short d=0;d<TDH;d+=2) {
    STEEL_PRAGMA_UNROLL
    for(short ik=0;ik<TK;++ik) {
      NAXTile<T,1,2> V;
      V.template load<T,LD,1>(KV+ik*16*LD+warp*128+d*16);
      NAXTile<T,1,1> Shi, Slo;
      for(short j=0;j<8;++j) {
        Shi.frag_at(0,0)[j]=T(S.frag_at(0,ik)[j]);
        float residual=S.frag_at(0,ik)[j]-float(Shi.frag_at(0,0)[j]);
        Slo.frag_at(0,0)[j]=T(residual);
      }
      BaseNAXFrag::mma(O.frag_at(0,d),O.frag_at(0,d+1),Shi.frag_at(0,0),
        metal::false_type{},V.frag_at(0,0),V.frag_at(0,1),metal::false_type{});
      BaseNAXFrag::mma(O.frag_at(0,d),O.frag_at(0,d+1),Slo.frag_at(0,0),
        metal::false_type{},V.frag_at(0,0),V.frag_at(0,1),metal::false_type{});
    }
  }
}
float2 inv=float2((sum_score.x>0.0f)?(1.0f/sum_score.x):0.0f,(sum_score.y>0.0f)?(1.0f/sum_score.y):0.0f);
O.template row_bin_op<QsaMul>(inv);
device T* Op=out+(((long)bb*Hq+hk*gqa)*qL+s)*BD+warp*128;
O.store_rows(Op,qL*BD,short(gqa));
#else
// One query and KV head per threadgroup; selected blocks ascend before the causal tail.
// PAIRED (GQA 8): rows fm + 8 of the tile are query t + 1's heads, so a 16-row tile carries two
// queries' 8 heads instead of leaving rows 8..15 idle. The pair walks the ascending union of the
// two rows' block lists (merged in threadgroup memory) and each row half masks the keys its query
// did not select. `PAIR` is a template argument: 1 only for the GQA-8 dense launch, so the GQA-12
// tile and the packed tile keep their threadgroup footprint.
constexpr int D = 256;
constexpr int TDH = 8;
constexpr int SB = 8;
constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
constexpr int UNI_CAP = 512;  // blocks a paired tile can union (QSA's top-k block count)
#ifdef QSA_SLAB
constexpr bool QSA_PAIR = false;
#else
constexpr bool QSA_PAIR = PAIR;
#endif
// Transposed exchange xchg[dh][f][i][lane]: lane is stride-1, so all 32 lanes hit distinct
// banks on both store and load (the old lane*8+i layout had an 8-way bank conflict).
// PAIR=0 stages both halves (4,096 B <= 8,192 B, 4 TG/core) with ONE barrier before the
// reads; PAIR=1 keeps a single transposed buffer (2,048 B: 2,048+4,104+1,028+8 = 7,188 B,
// PSO 7,200 B) so it stays under the 8,192 B cliff at 4 TG/core instead of crossing to
// 3 TG/core (9,236 B) for the sake of halving its barriers. `PAIR` is a template argument,
// so the dead branch of the exchange in QSA_NAX_STEP is eliminated at instantiation.
threadgroup float xchg[2][QSA_PAIR ? 1 : 2][8][32];
threadgroup uint uni[QSA_PAIR ? 2 * UNI_CAP + 2 : 1];   // block | row 0's tokens << 24 | row 1's << 27
threadgroup ushort dpre[QSA_PAIR ? UNI_CAP + 2 : 1];    // row 1's entries before j that row 0 also lists
threadgroup int sg_tot[2];

const int tq = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const ushort dh = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

#ifdef QSA_SLAB
const int qL = q_shape[2], kL = meta[0], KB = blocks_shape[2];
const int Hq = q_shape[1], Hk = meta[10], gqa = Hq / Hk;
const int n_slabs = meta[1], page_bytes = meta[2], blk_bytes = meta[3];
const int off_kq = meta[4], off_vq = meta[7];
const int tq_tail_phys = tail_phys[tq];
#else
const int qL = q_shape[2], kL = k_shape[2], KB = blocks_shape[2];
const int Hq = q_shape[1], Hk = k_shape[1], gqa = Hq / Hk;
#endif
const int bb = int(threadgroup_position_in_grid.z);
const float scale2 = scl[0] * 1.44269504089f;
// A 16-row tile holds 16 heads; at GQA 8 its rows 8..15 are idle, so a paired tile carries the
// heads of queries t0 and t0 + 1 and walks the union of their block picks.
const int t0 = QSA_PAIR ? 2 * tq : tq;
const bool has1 = QSA_PAIR && t0 + 1 < qL;
const int p = kL - qL + t0;
const int complete = (p + 1) >> 2;
const int nsel = min(KB, complete);
const int ntail = p + 1 - (complete << 2);
int U = nsel + (ntail > 0 ? 1 : 0);
const bool r1_ok = QSA_PAIR ? has1 : fm + 8 < gqa;
const int h0 = kvh * gqa + fm;
const int h1 = QSA_PAIR ? h0 : kvh * gqa + (r1_ok ? fm + 8 : fm);
const int t1 = has1 ? t0 + 1 : t0;

const int64_t sqh = q_strides[1], sql = q_strides[2];
const short fcol = 2 * fn;
#ifndef QSA_SLAB
const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
const device bfloat* kb = (const device bfloat*)k + bb * k_strides[0] + kvh * k_strides[1] + dh * 128 + fcol;
const device bfloat* vb = (const device bfloat*)v + bb * v_strides[0] + kvh * v_strides[1] + dh * 128 + fcol;
#endif
const device bfloat* qp0 = (const device bfloat*)q + bb * q_strides[0] + h0 * sqh + t0 * sql + dh * 128 + fcol;
const device bfloat* qp1 = (const device bfloat*)q + bb * q_strides[0] + h1 * sqh + t1 * sql + dh * 128 + fcol;
const device int* blk = blocks + bb * blocks_strides[0] + t0 * blocks_strides[1];

// Paired: merge the two rows' ascending lists (each the selection then the tail) into `uni`, an
// entry the block | row 0's visible tokens << 24 | row 1's << 27. Both rows mask what they skipped.
if (QSA_PAIR) {
  const int tid = dh * 32 + lane;
  const device int* blk1 = blk + blocks_strides[1];
  const int c1 = (p + 2) >> 2;
  const int nsel1 = has1 ? min(KB, c1) : 0;
  const int ntail1 = has1 ? p + 2 - (c1 << 2) : 0;
  const int LA = U;
  const int LB = nsel1 + (ntail1 > 0 ? 1 : 0);
  auto ea = [&](int i) -> int { return i < nsel ? blk[i] : complete; };
  auto eb = [&](int j) -> int { return j < nsel1 ? blk1[j] : c1; };
  auto lowA = [&](int x) -> int {
    int lo = 0, hi = LA;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (ea(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  auto lowB = [&](int x) -> int {
    int lo = 0, hi = LB;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (eb(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  // dpre[j]: row 1's entries before j that row 0 also lists (a run of RUN entries a thread).
  constexpr int RUN = (UNI_CAP + 1 + 63) / 64;
  const int j0 = tid * RUN;
  uint dup = 0;
  int c = 0;
  for (int r = 0; r < RUN && j0 + r < LB; ++r) {
    const int x = eb(j0 + r);
    const int l = lowA(x);
    if (l < LA && ea(l) == x) {
      dup |= 1u << r;
      ++c;
    }
  }
  int pre = simd_prefix_exclusive_sum(c);
  const int tot = simd_sum(c);
  if (lane == 0) sg_tot[dh] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dh == 1) pre += sg_tot[0];
  const int dups = sg_tot[0] + sg_tot[1];
  for (int r = 0; r < RUN && j0 + r < LB; ++r) {
    dpre[j0 + r] = ushort(pre);
    pre += (dup >> r) & 1;
  }
  if (tid == 0) dpre[LB] = ushort(dups);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < LA; i += 64) {
    const int x = ea(i);
    const int l = lowB(x);
    const bool both = l < LB && eb(l) == x;
    const uint n0 = i < nsel ? 4 : ntail;
    const uint n1 = both ? (l < nsel1 ? 4 : ntail1) : 0;
    uni[i + l - dpre[l]] = uint(x) | n0 << 24 | n1 << 27;
  }
  for (int j = tid; j < LB; j += 64) {
    const int x = eb(j);
    const int l = lowA(x);
    if (l < LA && ea(l) == x) continue;
    uni[j - dpre[j] + l] = uint(x) | uint(j < nsel1 ? 4 : ntail1) << 27;
  }
  U = LA + LB - dups;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const int nsteps = (U + SB - 1) / SB;

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
UNROLL for (short i = 0; i < 16; ++i) {
  of0[i] = 0.0f;
  of1[i] = 0.0f;
  of2[i] = 0.0f;
  of3[i] = 0.0f;
}
float max_s[2] = {-FLT_MAX, -FLT_MAX};
float sum_s[2] = {0.0f, 0.0f};

int nrow_b[4];
int ncol_n[2][2];  // [fragment][row half]
#ifdef QSA_SLAB
auto fetch = [&](int u0) {
  int lane_pb = -1;
  if (lane < SB) {
    const int u = u0 + int(lane);
    if (u < U) {
      const int pb_raw = (u < nsel) ? blk[u] : tq_tail_phys;
      if (pb_raw >= 0 && (uint(pb_raw) >> 4) < uint(n_slabs)) {
        lane_pb = pb_raw;
      }
    }
  }
  UNROLL for (short r = 0; r < 4; ++r) {
    const ushort idx = ushort((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
    nrow_b[r] = simd_shuffle(lane_pb, idx);
  }
  UNROLL for (short f = 0; f < 2; ++f) {
    const int u = u0 + 4 * f + (fn >> 2);
    const int nv = u < nsel ? 4 : (u < U ? ntail : 0);
    ncol_n[f][0] = nv;
    ncol_n[f][1] = nv;
  }
};
#else
auto blk_at = [&](int u) -> int { return QSA_PAIR ? int(uni[u] & 0xFFFFFFu) : (u < nsel ? blk[u] : complete); };
auto fetch = [&](int u0) {
  UNROLL for (short r = 0; r < 4; ++r) {
    const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
    nrow_b[r] = u < U ? blk_at(u) : 0;
  }
  UNROLL for (short f = 0; f < 2; ++f) {
    const int u = u0 + 4 * f + (fn >> 2);
    if (QSA_PAIR) {
      const uint e = u < U ? uni[u] : 0u;
      ncol_n[f][0] = int((e >> 24) & 7u);
      ncol_n[f][1] = int((e >> 27) & 7u);
    } else {
      ncol_n[f][0] = u < nsel ? 4 : (u < U ? ntail : 0);
      ncol_n[f][1] = ncol_n[f][0];
    }
  }
};
#endif
if (nsteps > 0) {
  fetch(0);
}

#ifdef QSA_SLAB
#define QSA_NAX_SETUP_ROWS(IS_FULL) \
  ulong k_off[4]; \
  ulong v_off[4]; \
  bool row_ok_s[4]; \
  UNROLL for (short r = 0; r < 4; ++r) { \
    const int pb = nrow_b[r]; \
    row_ok_s[r] = (pb >= 0); \
    const ulong base = row_ok_s[r] \
        ? (sushi_qsa_slab_blk_base(pb, page_bytes, blk_bytes) + ulong(kvh * 4 + (fm & 3)) * 512ul) \
        : 0ul; \
    k_off[r] = base + ulong(off_kq); \
    v_off[r] = base + ulong(off_vq); \
  }
#define QSA_NAX_LOAD_K(R, JJ) \
  (row_ok_s[(R)] ? *(const device vec<bfloat, 8>*)((const device bfloat*)(slab + k_off[(R)]) + dh * 128 + fcol + 32 * (JJ)) : vec<bfloat, 8>(0))
#define QSA_NAX_LOAD_V(R, ID) \
  (row_ok_s[(R)] ? *(const device vec<bfloat, 8>*)((const device bfloat*)(slab + v_off[(R)]) + dh * 128 + fcol + 16 * (ID)) : vec<bfloat, 8>(0))
#else
#define QSA_NAX_SETUP_ROWS(IS_FULL) \
  uint krow[4]; \
  UNROLL for (short r = 0; r < 4; ++r) { \
    krow[r] = (IS_FULL) ? uint(nrow_b[r] * 4 + (fm & 3)) : uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1)); \
  }
#define QSA_NAX_LOAD_K(R, JJ) (*(const device vec<bfloat, 8>*)(kb + (krow[(R)] * skl + 32 * (JJ))))
#define QSA_NAX_LOAD_V(R, ID) (*(const device vec<bfloat, 8>*)(vb + (krow[(R)] * svl + 16 * (ID))))
#endif

#define QSA_NAX_STEP(IS_FULL) \
  do { \
    QSA_NAX_SETUP_ROWS(IS_FULL); \
    int nvis[2][2]; \
    if (!(IS_FULL)) { \
      UNROLL for (short f = 0; f < 2; ++f) { \
        nvis[f][0] = ncol_n[f][0]; \
        nvis[f][1] = ncol_n[f][1]; \
      } \
    } \
    if (step + 1 < nsteps) { \
      fetch((step + 1) * SB); \
    } \
    auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>(); \
    UNROLL for (short i = 0; i < 16; ++i) { \
      s_ct[i] = 0.0f; \
    } \
    UNROLL for (short jj = 0; jj < TDH / 2; ++jj) { \
      const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj); \
      const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0); \
      const vec<bfloat, 8> a0 = QSA_NAX_LOAD_K(0, jj); \
      const vec<bfloat, 8> a1 = QSA_NAX_LOAD_K(1, jj); \
      const vec<bfloat, 8> a2 = QSA_NAX_LOAD_K(2, jj); \
      const vec<bfloat, 8> a3 = QSA_NAX_LOAD_K(3, jj); \
      UNROLL for (short j = 0; j < 4; ++j) { \
        qa_ct[j] = qa[j]; \
        qa_ct[4 + j] = qb[j]; \
        qa_ct[8 + j] = qa[4 + j]; \
        qa_ct[12 + j] = qb[4 + j]; \
        kb_ct[j] = a0[j]; \
        kb_ct[4 + j] = a1[j]; \
        kb_ct[8 + j] = a2[j]; \
        kb_ct[12 + j] = a3[j]; \
        kb_ct[16 + j] = a0[4 + j]; \
        kb_ct[20 + j] = a1[4 + j]; \
        kb_ct[24 + j] = a2[4 + j]; \
        kb_ct[28 + j] = a3[4 + j]; \
      } \
      qk_op.run(qa_ct, kb_ct, s_ct); \
    } \
    vec<float, 8> s[2]; \
    UNROLL for (short i = 0; i < 8; ++i) { \
      s[0][i] = s_ct[i]; \
      s[1][i] = s_ct[8 + i]; \
    } \
    if (QSA_PAIR) { \
      UNROLL for (short f = 0; f < 2; ++f) { \
        UNROLL for (short i = 0; i < 8; ++i) { \
          xchg[dh][0][i][lane] = s[f][i]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        UNROLL for (short i = 0; i < 8; ++i) { \
          s[f][i] += xchg[1 - dh][0][i][lane]; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
    } else { \
      UNROLL for (short f = 0; f < 2; ++f) { \
        UNROLL for (short i = 0; i < 8; ++i) { \
          xchg[dh][f][i][lane] = s[f][i]; \
        } \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      UNROLL for (short f = 0; f < 2; ++f) { \
        UNROLL for (short i = 0; i < 8; ++i) { \
          s[f][i] += xchg[1 - dh][f][i][lane]; \
        } \
      } \
      if (step + 1 < nsteps) { \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
      } \
    } \
    if (IS_FULL) { \
      UNROLL for (short f = 0; f < 2; ++f) { \
        s[f] *= scale2; \
      } \
    } else { \
      UNROLL for (short f = 0; f < 2; ++f) { \
        UNROLL for (short j = 0; j < 4; ++j) { \
          s[f][j] = j < nvis[f][0] ? s[f][j] * scale2 : -INFINITY; \
          s[f][4 + j] = j < nvis[f][1] ? s[f][4 + j] * scale2 : -INFINITY; \
        } \
      } \
    } \
    float factor[2]; \
    UNROLL for (short i = 0; i < 2; ++i) { \
      float m = -INFINITY; \
      UNROLL for (short f = 0; f < 2; ++f) { \
        m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3]))); \
      } \
      m = max(m, simd_shuffle_xor(m, ushort(1))); \
      m = max(m, simd_shuffle_xor(m, ushort(8))); \
      const float new_max = max(max_s[i], m); \
      float rs = 0.0f; \
      UNROLL for (short f = 0; f < 2; ++f) { \
        UNROLL for (short j = 0; j < 4; ++j) { \
          s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max); \
          rs += s[f][4 * i + j]; \
        } \
      } \
      rs += simd_shuffle_xor(rs, ushort(1)); \
      rs += simd_shuffle_xor(rs, ushort(8)); \
      factor[i] = fast::exp2(max_s[i] - new_max); \
      max_s[i] = new_max; \
      sum_s[i] = sum_s[i] * factor[i] + rs; \
    } \
    if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) { \
      UNROLL for (short h = 0; h < 2; ++h) { \
        UNROLL for (short j = 0; j < 4; ++j) { \
          of0[8 * h + j] *= factor[0]; \
          of0[8 * h + 4 + j] *= factor[1]; \
          of1[8 * h + j] *= factor[0]; \
          of1[8 * h + 4 + j] *= factor[1]; \
          of2[8 * h + j] *= factor[0]; \
          of2[8 * h + 4 + j] *= factor[1]; \
          of3[8 * h + j] *= factor[0]; \
          of3[8 * h + 4 + j] *= factor[1]; \
        } \
      } \
    } \
    UNROLL for (short f = 0; f < 2; ++f) { \
      vec<PT, 8> pc[PV_TERMS]; \
      { \
        vec<float, 8> rest = s[f]; \
        UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) { \
          UNROLL for (short i = 0; i < 8; ++i) { \
            const PT piece = PT(rest[i]); \
            pc[tt][i] = piece; \
            rest[i] -= float(piece); \
          } \
        } \
      } \
      UNROLL for (short id = 0; id < TDH; id += 2) { \
        const vec<bfloat, 8> ra = QSA_NAX_LOAD_V(2 * f, id); \
        const vec<bfloat, 8> rb = QSA_NAX_LOAD_V(2 * f + 1, id); \
        UNROLL for (short j = 0; j < 4; ++j) { \
          vb_ct[j] = ra[j]; \
          vb_ct[4 + j] = rb[j]; \
          vb_ct[8 + j] = ra[4 + j]; \
          vb_ct[12 + j] = rb[4 + j]; \
          if (PV_K == 32) { \
            vb_ct[16 + j] = ra[j]; \
            vb_ct[20 + j] = rb[j]; \
            vb_ct[24 + j] = ra[4 + j]; \
            vb_ct[28 + j] = rb[4 + j]; \
          } \
        } \
        UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) { \
          UNROLL for (short i = 0; i < 8; ++i) { \
            pa_ct[i] = pc[tt][i]; \
            if (PV_K == 32) { \
              pa_ct[8 + i] = pc[tt + 1][i]; \
            } \
          } \
          if (id == 0) { \
            pv_op.run(pa_ct, vb_ct, of0); \
          } else if (id == 2) { \
            pv_op.run(pa_ct, vb_ct, of1); \
          } else if (id == 4) { \
            pv_op.run(pa_ct, vb_ct, of2); \
          } else { \
            pv_op.run(pa_ct, vb_ct, of3); \
          } \
        } \
      } \
    } \
  } while (0)

// Peeled interior loop: every block u < full_steps * SB <= nsel has 4 valid keys strictly < kL.
// In PAIR mode blocks in `uni` can be visible to only one query half, so every step uses IS_FULL=0.
const int full_steps = QSA_PAIR ? 0 : (nsel / SB);
for (int step = 0; step < full_steps; ++step) {
  QSA_NAX_STEP(1);
}
for (int step = full_steps; step < nsteps; ++step) {
  QSA_NAX_STEP(0);
}
#undef QSA_NAX_STEP
#undef QSA_NAX_SETUP_ROWS
#undef QSA_NAX_LOAD_K
#undef QSA_NAX_LOAD_V

UNROLL for (short i = 0; i < 2; ++i) {
  if (i == 1 && !r1_ok) {
    continue;
  }
  const float rr = (sum_s[i] > 0.0f) ? (1.0f / sum_s[i]) : 0.0f;
  device bfloat* o = (device bfloat*)out + ((size_t(bb) * size_t(Hq) + (i == 0 ? h0 : h1)) * qL + (i == 0 ? t0 : t1)) * D + dh * 128 + fcol;
  UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
    vec<bfloat, 8> w;
    UNROLL for (short j = 0; j < 4; ++j) {
      float e0, e1;
      if (jj == 0) {
        e0 = of0[4 * i + j];
        e1 = of0[8 + 4 * i + j];
      } else if (jj == 1) {
        e0 = of1[4 * i + j];
        e1 = of1[8 + 4 * i + j];
      } else if (jj == 2) {
        e0 = of2[4 * i + j];
        e1 = of2[8 + 4 * i + j];
      } else {
        e0 = of3[4 * i + j];
        e1 = of3[8 + 4 * i + j];
      }
      w[j] = bfloat(e0 * rr);
      w[4 + j] = bfloat(e1 * rr);
    }
    *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
  }
}
#endif
