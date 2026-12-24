//! Muse-Glimmer-1.5 offline KLD capture hooks (`arch.zig:kld`).
//! Standard Sushi KLD capture/eval runs directly through `RuntimeTraits.forward` (BF16 teacher
//! with `--kv-quant 16`/`off`, or `sym_i8_gs16` with `--kv-quant 8`, on BF16 or QAD INT4 checkpoints).
const kld = @import("../kld.zig");
const expectError = @import("../test_expect.zig").expectError;
const ModelConfig = @import("../model.zig").ModelConfig;
const g_flags = @import("glimmer_flags.zig");

pub fn refuse(_: *const ModelConfig, opts: kld.Options) !void {
    if (opts.kv_quant_given and !g_flags.storesKv(opts.kv_quant_config)) {
        return error.GlimmerKvWidthUnsupported;
    }
}

pub fn beforeLoad(config: *ModelConfig, opts: kld.Options) !void {
    if (opts.kv_quant_given) {
        if (!g_flags.storesKv(opts.kv_quant_config)) return error.GlimmerKvWidthUnsupported;
        config.overrides.kv_quant = opts.kv_quant_config;
        g_flags.configureKv(config, opts.kv_quant_config);
    }
}

test "glimmer_kld_capture: validates kv_quant options cleanly" {
    const mc: ModelConfig = .{ .model_type = "muse_glimmer" };
    var opts: kld.Options = .{ .kv_quant_given = true, .kv_quant_config = .dense };
    try refuse(&mc, opts);
    opts.kv_quant_config = .engine_default;
    try refuse(&mc, opts);
    opts.kv_quant_config = .affine(6);
    try expectError(error.GlimmerKvWidthUnsupported, refuse(&mc, opts));
}
