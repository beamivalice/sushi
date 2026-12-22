//! Minimal scoped `tensor_host` root for `bento_codecs.o` (`src/bento/codecs_unit.zig`).
//!
//! Exposes core Metal/timeline/IO/unit-ABI surfaces plus optional Step-5 vision config/census
//! metadata required by `src/bento/codecs/vision_affine.zig` (`bento vision` on Step-5 packs).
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

const step5_decls = struct {
    pub const config = @import("step5/step5_config.zig"); // arch:step5
    pub const census = @import("step5/step5_census.zig"); // arch:step5
};
pub const has_step5: bool = @hasDecl(step5_decls, "config");
pub const step5_config = if (has_step5) step5_decls.config else struct {};
pub const step5_census = if (has_step5) step5_decls.census else struct {};
