//! Pure std-only imatrix naming leaf shared by `src/imatrix.zig`, `src/arch/vtable.zig`,
//! and `src/arch/offline.zig`. Zero internal imports.

/// Type-erased handle to `imatrix.Collector` across vtable and unit boundaries.
pub const CollectorOpaque = opaque {};

/// How the SOURCE checkpoint names a decoder layer and the layer's expert block. The converter looks the imatrix up
/// by those names, never by the engine's internal module names, and they differ per checkpoint. An arch declares
/// its own (`imatrix_naming` in its `kld` module).
pub const Naming = struct {
    layer_prefix: []const u8,
    /// What follows the layer index in the name of the layer's expert block.
    experts_infix: []const u8 = ".mlp.experts.",
};
