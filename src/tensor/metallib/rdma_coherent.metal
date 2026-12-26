#pragma METAL internals : enable

#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope thread_scope_system =
    static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}

#include <metal_atomic>

// Copy device-coherent `src` (reading GPU L2) into a dedicated `coherent(system)` staging
// buffer `dst` that is never written by non-coherent GPU kernels, so CPU/RDMA immediately
// observes the exact written bytes once `sushi_rdma_fence_update` signals without waiting
// for command-buffer completion to flush dirty GPU L2 lines to SLC.
[[kernel]] void sushi_rdma_stage_copy(
    const device uchar* src [[buffer(0)]],
    volatile coherent(system) device uchar* dst [[buffer(1)]],
    const constant uint& nbytes [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  const uint words = nbytes >> 2;
  if (index < words) {
    const uint v = reinterpret_cast<const device uint*>(src)[index];
    reinterpret_cast<volatile coherent(system) device uint*>(dst)[index] = v;
  } else if (index == words) {
    const uint base = words << 2;
    for (uint b = base; b < nbytes; ++b) {
      dst[b] = src[b];
    }
  }
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      metal::thread_scope_system);
}

// Multi-TG vectorized 16B (`uint4`) staging copy for payloads > 16 KiB (16B-aligned).
// Preserves full multi-TG GPU DRAM parallelism while replacing per-thread system fences
// with one threadgroup_barrier(mem_device) + one thread-0 system fence per threadgroup.
[[kernel]] void sushi_rdma_stage_copy_v4(
    const device uint4* src [[buffer(0)]],
    volatile coherent(system) device uint4* dst [[buffer(1)]],
    const constant uint& nvecs [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint ntg [[threadgroups_per_grid]]) {
  const uint stride = ntg * tpg;
  for (uint i = gid * tpg + tid; i < nvecs; i += stride) {
    dst[i] = src[i];
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_device);
  if (tid == 0) {
    metal::atomic_thread_fence(
        metal::mem_flags::mem_device,
        metal::memory_order_seq_cst,
        metal::thread_scope_system);
  }
}

// Single-TG fused 16B (`uint4`) staging copy + release fence signal, strictly gated by host
// dispatch to small 16B-aligned payloads (<= 16 KiB, e.g. c=1 10 KiB BF16 allreduce).
// Eliminates the separate `sushi_rdma_fence_update` dispatch and intervening memory barrier.
[[kernel]] void sushi_rdma_stage_signal(
    const device uint4* src [[buffer(0)]],
    volatile coherent(system) device uint4* dst [[buffer(1)]],
    volatile coherent(system) device uint* timestamp [[buffer(2)]],
    const constant uint2& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
  const uint nvecs = params.x;
  for (uint i = tid; i < nvecs; i += tpg) {
    dst[i] = src[i];
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_device);
  if (tid == 0) {
    metal::atomic_thread_fence(
        metal::mem_flags::mem_device,
        metal::memory_order_seq_cst,
        metal::thread_scope_system);
    timestamp[0] = params.y;
    metal::atomic_thread_fence(
        metal::mem_flags::mem_device,
        metal::memory_order_seq_cst,
        metal::thread_scope_system);
  }
}

// Single-thread release fence update: orders prior system-coherent writes before publishing
// `timestamp[0] = value`, then fences after so the CPU spin sees the update promptly.
[[kernel]] void sushi_rdma_fence_update(
    volatile coherent(system) device uint* timestamp [[buffer(0)]],
    constant uint& value [[buffer(1)]]) {
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      metal::thread_scope_system);
  timestamp[0] = value;
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      metal::thread_scope_system);
}
