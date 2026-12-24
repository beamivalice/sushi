//! Minimal scoped `tensor_host` root for `bento_codecs.o` (`src/bento/codecs_unit.zig`).
//!
//! Exposes core Metal/timeline/IO/unit-ABI surfaces.
//! Imports ZERO `kld`, ZERO `imatrix`, ZERO `trunk`, ZERO `model_parse`/`model_weights`,
//! ZERO `tokenizer`, ZERO `dsv41`, ZERO `qwen4`, and ZERO `mistral5`.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
