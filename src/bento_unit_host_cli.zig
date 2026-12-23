//! Minimal scoped `tensor_host` root for `bento.o` (`src/bento/unit.zig`).
//!
//! Covers only what `bento/unit.zig`, `cli.zig`, `core/*`, `codecs/call.zig`, and
//! `arch/*_call.zig` read at runtime under `-Dunits=true`: core host leaves + `tokenizer`.
//! Imports ZERO `dsv41/*`, ZERO `qwen4/*`, ZERO `step5/*`, ZERO `mistral5/*`,
//! ZERO `kld`, ZERO `imatrix`, ZERO `trunk`, and ZERO `model*`.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;
