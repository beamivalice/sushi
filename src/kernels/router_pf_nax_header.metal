#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <typename U>
inline uint4 rpf_ld_u4_aligned(const device U* p) {
  return *(const device uint4*)p;
}
template <typename U>
inline uint4 rpf_ld_u4_aligned(const constant U* p) {
  return *(const constant uint4*)p;
}
template <typename U>
inline uint4 rpf_ld_u4_scalar(const device U* p) {
  return uint4(
      uint(as_type<ushort>(p[0])) | (uint(as_type<ushort>(p[1])) << 16),
      uint(as_type<ushort>(p[2])) | (uint(as_type<ushort>(p[3])) << 16),
      uint(as_type<ushort>(p[4])) | (uint(as_type<ushort>(p[5])) << 16),
      uint(as_type<ushort>(p[6])) | (uint(as_type<ushort>(p[7])) << 16));
}
template <typename U>
inline uint4 rpf_ld_u4_scalar(const constant U* p) {
  return uint4(
      uint(as_type<ushort>(p[0])) | (uint(as_type<ushort>(p[1])) << 16),
      uint(as_type<ushort>(p[2])) | (uint(as_type<ushort>(p[3])) << 16),
      uint(as_type<ushort>(p[4])) | (uint(as_type<ushort>(p[5])) << 16),
      uint(as_type<ushort>(p[6])) | (uint(as_type<ushort>(p[7])) << 16));
}
