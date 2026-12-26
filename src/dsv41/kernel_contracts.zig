//! Pure zero-import kernel dispatch and metallib FC-filter contracts for DSv4.1.
//!
//! Shared between runtime launchers (`dsv41_kernels.zig`) and `sushi.metallib` codegen/resolution
//! (`metallib.zig`) so runtime guards and precompiled metallib filters cannot drift.
//! Deliberately imports ZERO runtime or MLX modules so `metallib_resolve.o` and `dsv41_forward.o`
//! stay strictly decoupled.

/// Dispatch and metallib FC-filter contract for `dsv41_dequant_comp_fp4`.
pub const DequantCompFp4 = struct {
    pub fn groupFits(d: usize, group: usize) bool {
        return (d == 256 or d == 512) and
            (group == 8 or group == 16 or (group >= 32 and group % 32 == 0)) and
            d % group == 0;
    }

    pub fn fits(d: usize, group: usize, mode: c_int) bool {
        return groupFits(d, group) and (mode == 1 or mode == 2);
    }
};
