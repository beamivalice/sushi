//! Minimal scoped `tensor_host` root for `bento_dsv41.o` (`src/bento/arch_dsv41_unit.zig`).
//!
//! Exposes core host leaves + DeepSeek-V4.1 convert/fold dependencies (`tokenizer`,
//! `model_parse`, `model_weights`, `trunk`, `dsv41_{model,state,config,source}`).
//! Imports ZERO `qwen4/*`, ZERO `step5/*`, ZERO `mistral5/*`, ZERO `kld`, and ZERO `imatrix`.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const model_parse = @import("model_parse.zig");
pub const model_weights = @import("model_weights.zig");
pub const trunk = @import("trunk.zig");
pub const dsv41_model = @import("dsv41/dsv41_forward_call.zig");
pub const dsv41_state = @import("dsv41/dsv41_state.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
