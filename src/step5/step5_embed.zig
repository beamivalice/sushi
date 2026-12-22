//! Step-5-Preview STQ embedding gather on GPU: thin re-export of shared `exl3.stq_embed`
//! (includes the fused single-token in-register Hadamard `Gather.rowFromId` kernel).
const stq_embed = @import("sushi_trellis").stq_embed;

pub const group_blocks = stq_embed.group_blocks;
pub const launchBlocks = stq_embed.launchBlocks;
pub const COLS_SOURCE = stq_embed.COLS_SOURCE;
pub const ROWS_SOURCE = stq_embed.ROWS_SOURCE;
pub const ROW_FROM_ID_SOURCE = stq_embed.ROW_FROM_ID_SOURCE;
pub const Gather = stq_embed.Gather;
