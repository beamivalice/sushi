//! Minimal scoped `tensor_host` root for `bento_mistral5.o` (`src/bento/arch_mistral5_unit.zig`).
//!
//! Exposes core host leaves + `tokenizer` + Mistral-5 calibration token-backfill hook.
//! Imports ZERO `qwen4/*`, ZERO `dsv41/*`, ZERO `step5/*`, ZERO `kld`,
//! ZERO `imatrix`, ZERO `trunk`, and ZERO `model*`.
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const shared_cell = @import("shared_cell.zig");
pub const tokenizer = @import("text_chat.zig").tokenizer;

const mistral5_decls = struct {
    pub const calib_capture = @import("mistral5/mistral5_calib_capture.zig"); // arch:mistral5
};
pub const has_mistral5: bool = @hasDecl(mistral5_decls, "calib_capture");
pub const mistral5_calib_capture = if (has_mistral5) mistral5_decls.calib_capture else struct {};
