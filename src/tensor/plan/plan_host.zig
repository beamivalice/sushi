//! Higher-level D97 planning modules (`arena_host`, `dispatch`, `cliffs`, `fixed_ring`,
//! `sample_arena`, `encode_media`) split out of `plan_api.zig` so `tensor/core.zig` and
//! `tensor/matmul.zig` (Cooler) never pull `expert_stream`, `exl3`, `sampler`, or `mlx_pages`.
pub const arena_host = @import("arena_host.zig");
pub const dispatch = @import("dispatch.zig");
pub const cliffs = @import("cliffs.zig");
pub const fixed_ring = @import("fixed_ring.zig");
pub const sample_arena = @import("sample_arena.zig");
pub const encode_media = @import("encode_media.zig");
