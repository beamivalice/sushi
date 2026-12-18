//! What `sushi kld` asks of Mistral 5 (`arch.zig` `kld`, reached through `src/arch/offline.zig`). Capture and compare
//! run the generic path; the KV width is refused by the launch settings (`mistral5_flags.kvQuantRequestRefusal`).
//! Options the forward does not act on are refused by name before load.
const std = @import("std");
const kld = @import("../kld.zig");
const model = @import("../model.zig");

pub fn refuse(config: *const model.ModelConfig, opts: kld.Options) !void {
    _ = config;
    if (!opts.qwen_gdn_f32) return error.Mistral5HasNoQwenGdnState;
    // The forward reports neither block boundaries (three residual streams) nor expert activations.
    if (opts.hidden_out.len > 0) return error.Mistral5HiddenCaptureUnsupported;
    if (opts.imatrix_out.len > 0) return error.Mistral5ImatrixCaptureUnsupported;
}

const testing = std.testing;

test "kld: mistral5 refuses the options its forward does not act on by name" {
    const config = model.ModelConfig{ .model_type = "mistral5" };
    try refuse(&config, .{});
    try refuse(&config, .{ .command = .compare });
    try testing.expectError(error.Mistral5HasNoQwenGdnState, refuse(&config, .{ .qwen_gdn_f32 = false }));
    try testing.expectError(error.Mistral5HiddenCaptureUnsupported, refuse(&config, .{ .hidden_out = "/x" }));
    try testing.expectError(error.Mistral5ImatrixCaptureUnsupported, refuse(&config, .{ .imatrix_out = "/x.safetensors" }));
}
