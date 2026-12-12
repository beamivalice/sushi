// Adapted from Apple's rms_single_row; preserve its four-value reduction and BF16 rounding.
// H is a multiple of 128 at every launch (hc_prefill norm()/eligible()), so each thread's
// tid*4 quartet is 8 B aligned and one vec<T, 4> covers it; nsg == H / 128 simdgroups exist.
const int row=threadgroup_position_in_grid.x;
const int h=row%HC, token=row/HC;
const int tid=thread_index_in_threadgroup, lane=thread_index_in_simdgroup;
const int sg=simdgroup_index_in_threadgroup;
const int nsg=(H/4+31)/32;
threadgroup float partial[32];
threadgroup float inv;
const long base=(long)tid*4;
vec<T,4> xv4=*(const device vec<T,4>*)(x+(long)row*H+base);
if(WR) {
  const float inj=float(wi[token*HC+h]);
  const vec<T,4> wov=*(const device vec<T,4>*)(wo+(long)token*H+base);
  vec<T,4> sv;
  for(int i=0;i<4;i++) {
    T delta=T(float(wov[i])*inj);
    sv[i]=T(float(xv4[i])+float(delta));
  }
  *(device vec<T,4>*)(stream+(long)row*H+base)=sv;
  xv4=sv;
}
float xv[4], acc=0;
for(int i=0;i<4;i++) { xv[i]=float(xv4[i]); acc+=xv[i]*xv[i]; }
acc=simd_sum(acc);
if(lane==0)partial[sg]=acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0) { const float v=lane<nsg ? partial[lane] : 0.0f; acc=simd_sum(v); if(lane==0)inv=metal::precise::rsqrt(acc/float(H)+eps); }
threadgroup_barrier(mem_flags::mem_threadgroup);
const vec<T,4> wv=*(const device vec<T,4>*)(w+(long)h*H+base);
vec<T,4> nv;
for(int i=0;i<4;i++) nv[i]=T(float(T(xv[i]*inv))*float(wv[i]));
*(device vec<T,4>*)(normed+(long)row*H+base)=nv;
