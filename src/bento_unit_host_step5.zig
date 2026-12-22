//! Minimal scoped `tensor_host` root for `bento_step5.o` (`src/bento/arch_step5_unit.zig`).
//!
//! Exposes core host leaves + `tokenizer` + Step-5 config/census metadata.
//! Imports ZERO `qwen4/*`, ZERO `dsv41/*`, ZERO `mistral5/*`, ZERO `kld`,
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

const step5_decls = struct {
    pub const config = @import("step5/step5_config.zig"); // arch:step5
    pub const census = @import("step5/step5_census.zig"); // arch:step5
};
pub const has_step5: bool = @hasDecl(step5_decls, "config");
pub const step5_config = if (has_step5) step5_decls.config else struct {};
pub const step5_census = if (has_step5) step5_decls.census else struct {};
