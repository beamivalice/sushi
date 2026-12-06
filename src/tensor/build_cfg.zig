//! Single comptime switch for optional MLX linkage (`-Dmlx=true|false`).
//! Uses `@hasDecl` so build-time tools (`gen-metallib`), minimal host checks
//! (`exl3-host-check`), and external hosts that do not define `enable_mlx` default to `true`.
const bo = @import("build_options");

pub const enable_mlx: bool = if (@hasDecl(bo, "enable_mlx")) bo.enable_mlx else true;
