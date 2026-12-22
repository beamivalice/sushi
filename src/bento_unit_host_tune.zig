//! Minimal scoped `tensor_host` root for `bento_tune.o` (`src/bento/tune_unit.zig`).
//!
//! Covers only what `src/bento/tune/*` reads at runtime: core host leaves + `dsv41_config`
//! and `dsv41_engram` (`tune_dsv41.zig`). Imports ZERO `qwen4/*`, ZERO `step5/*`,
//! ZERO `mistral5/*`, ZERO `kld`, ZERO `imatrix`, ZERO `trunk`, and ZERO `tokenizer`.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_engram = @import("dsv41/dsv41_engram.zig");
