// Sushi Cooler function-constant block-sort wrapper — adapted from MLX's
// MIT-licensed mlx/backend/metal/kernels/sort.h (Copyright (c) 2023-2024 Apple
// Inc., see NOTICE). Folds arg_sort into [[function_constant(0)]].

#pragma once

constant bool fc_arg_sort [[function_constant(0)]];

template <typename T, short BLOCK_THREADS, short N_PER_THREAD>
[[kernel, max_total_threads_per_threadgroup(BLOCK_THREADS)]] void block_sort_fc(
    const device T* inp [[buffer(0)]],
    device uint8_t* out [[buffer(1)]],
    const constant int& size_sorted_axis [[buffer(2)]],
    const constant int& in_stride_sorted_axis [[buffer(3)]],
    const constant int& out_stride_sorted_axis [[buffer(4)]],
    const constant int& in_stride_segment_axis [[buffer(5)]],
    const constant int& out_stride_segment_axis [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  constexpr short N_PER_BLOCK = BLOCK_THREADS * N_PER_THREAD;
  threadgroup T tgp_vals[N_PER_BLOCK];
  if (fc_arg_sort) {
    threadgroup uint tgp_idxs[N_PER_BLOCK];
    KernelMergeSort<T, uint32_t, true, BLOCK_THREADS, N_PER_THREAD>::block_sort(
        inp,
        reinterpret_cast<device uint32_t*>(out),
        size_sorted_axis,
        in_stride_sorted_axis,
        out_stride_sorted_axis,
        in_stride_segment_axis,
        out_stride_segment_axis,
        tgp_vals,
        tgp_idxs,
        tid,
        lid);
  } else {
    KernelMergeSort<T, T, false, BLOCK_THREADS, N_PER_THREAD>::block_sort(
        inp,
        reinterpret_cast<device T*>(out),
        size_sorted_axis,
        in_stride_sorted_axis,
        out_stride_sorted_axis,
        in_stride_segment_axis,
        out_stride_segment_axis,
        tgp_vals,
        nullptr,
        tid,
        lid);
  }
}
