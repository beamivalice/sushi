//! Minimal scoped `tensor_host` root for `bento_qwen4.o` (`src/bento/arch_qwen4_unit.zig`).
//!
//! Exposes core host leaves + Qwen4 capture/loop-fold dependencies (`tokenizer`, `kld`,
//! `imatrix`, `model_handle`, `model_parse`, `trunk`, `qwen4_loop`).
//! Imports ZERO `dsv41/*`, ZERO `step5/*`, and ZERO `mistral5/*`.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const kld_mlb_backend = @import("kld_mlb_backend.zig");
pub const shared_cell = @import("shared_cell.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const model_parse = @import("model_parse.zig");
pub const trunk = @import("trunk.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
