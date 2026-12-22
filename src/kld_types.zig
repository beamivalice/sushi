//! Shared KLD data types (`Command`, `Options`, `Out`, `Loaded`) split out of `src/kld.zig`
//! so `src/arch/vtable.zig`, `src/arch/offline.zig`, and architecture units never pull
//! `src/kld.zig` (which imports `model_load/*`, `cli_error.zig`, `kld_fixture.zig`, etc.).
const std = @import("std");
const kld_abi = @import("kld_abi.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const chat_mod = @import("text_chat.zig").chat;
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const trunk = @import("trunk.zig");

pub const LoadedOpaque = kld_abi.LoadedOpaque;
pub const Command = kld_abi.Command;
pub const Options = kld_abi.Options;
pub const Out = kld_abi.Out;

pub const Loaded = struct {
    pub inline fn toOpaque(self: *Loaded) *LoadedOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *LoadedOpaque) *Loaded {
        return @ptrCast(@alignCast(p));
    }

    allocator: std.mem.Allocator,
    io: std.Io,
    config: model_mod.ModelConfig,
    tok: tokenizer_mod.Tokenizer,
    chat_config: chat_mod.ChatConfig,
    weights: model_weights.Weights,
    xfm: trunk.Trunk,

    pub fn deinit(self: *Loaded) void {
        const allocator = self.allocator;
        self.xfm.deinit();
        self.weights.deinit();
        self.chat_config.deinit();
        self.tok.deinit();
        if (@import("arch/config.zig").tagOf(&self.config)) |tag| {
            if (@import("arch/vtable.zig").get(tag).offline.after_unload) |f| f(&self.config);
        }
        self.config.deinit(allocator);
        allocator.destroy(self);
    }
};
