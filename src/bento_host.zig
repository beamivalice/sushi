//! `mlx_host` root for the standalone zero-MLX `bento` converter binary.
//!
//! Exposes only the host modules `sushi_encoder`, `sushi_exl3`, and `bento_main.zig` need
//! (zero HTTP/WebUI/MCP/scheduler/vision-codec/GLM/MiMo/MLX). Compiled with `enable_mlx = false`
//! and `archs = &.{ "qwen4", "dsv41" }`, while directly exposing pure-host `hy4_*` and `step5_*`
//! config/census leaves so `bento` converts all supported model families without pulling their
//! runtime forward graphs.
const std = @import("std");
const registry = @import("arch/registry.zig");

pub const mlx = @import("mlx.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const tokenizer = @import("text/tokenizer.zig");
pub const kld = @import("kld.zig");
pub const imatrix = @import("imatrix.zig");
pub const model_handle = @import("model_handle.zig");
pub const trunk = @import("trunk.zig");
pub const dsv41_model = @import("dsv41/dsv41_model.zig");
pub const dsv41_config = @import("dsv41/dsv41_config.zig");
pub const dsv41_engram = @import("dsv41/dsv41_engram.zig");
pub const dsv41_source = @import("dsv41/dsv41_source.zig");
pub const dsv41_scope = @import("dsv41/dsv41_scope.zig");
pub const cooler_side = @import("cooler_side.zig");
pub const dsv41_kld_capture = @import("dsv41/kld_capture.zig");
pub const hy4_config = @import("hy4flash/hy4_config.zig");
pub const hy4_census = @import("hy4flash/hy4_census.zig");
/// `bento` compiles only `qwen4` and `dsv41` into `registry.Tag`, yet still converts `step5` packs
/// via pure-host `step5_config` + `step5_census` whenever `step5` is registered in the tree.
pub const has_step5 = blk: {
    for (registry.registered_names) |name| {
        if (std.mem.eql(u8, name, "step5")) break :blk true;
    }
    break :blk false;
};
pub const step5_config = registry.RegisteredDecl("step5", "config");
pub const step5_census = registry.RegisteredDecl("step5", "census");
pub const expert_io = @import("expert_io.zig");
pub const model = @import("model.zig");
pub const model_parse = @import("model_parse.zig");
pub const model_weights = @import("model_weights.zig");
pub const qwen4_loop = @import("qwen4/qwen4_loop.zig");
pub const mistral5_calib_capture = @import("mistral5/mistral5_calib_capture.zig");

/// Route `bento tune` through the standalone `bento_tune.o` object (`sushi_bento_tune_run`)
/// so `src/bento/tune/*.zig` compiles in parallel with `bento` and `sushi`.
pub const bento_tune_extern: bool = true;

// Entrypoint helpers consumed by `src/bento_main.zig` (kept in `bento_host` so `src/` files
// belong to a single Zig module).
pub const pipeline_manifest = @import("pipeline_manifest.zig");
pub const arch_config = @import("arch/config.zig");
pub const cli_error = @import("cli_error.zig");

comptime {
    if (mlx.enable_mlx) @compileError("bento must compile with enable_mlx = false (zero MLX)");
}
