//! Split-K group accumulation MSL kernel source (src/tensor/matmul.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const group_accum_source =
    \\const int mn = MN;
    \\const int at = int(thread_position_in_grid.x);
    \\const int g = at / mn;
    \\const int e = at - g * mn;
    \\const device float* part = parts + (size_t)(g * PARTS) * (size_t)mn + (size_t)e;
    \\float v = 0.0f;
    \\for (int i = 0; i < PARTS; ++i) v += part[(size_t)i * (size_t)mn];
    \\out[at] = OUT_T(v);
;
