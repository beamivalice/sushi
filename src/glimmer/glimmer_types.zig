//! Shared opaque handles, forward hooks (Wave 2B vision inputs_embeds & Wave 2C DFlash-2 taps),
//! and KV layout constants for Muse-Glimmer-1.5.
const std = @import("std");
const api = @import("../tensor/api.zig");
const kv_quant = @import("../kv_quant_config.zig");
const ModelConfig = @import("../model.zig").ModelConfig;
const unit_call = @import("../unit_call.zig");
const g_cfg = @import("glimmer_config.zig");

pub const Arr = api.Arr;

pub const ModelOpaque = opaque {};

pub const max_layers: usize = 128;
pub const max_swa_layers: usize = 96;
pub const max_full_layers: usize = 64;
pub const max_batch: usize = 64;
pub const max_group_rows: usize = 4096;
pub const max_tap_layers: usize = 8;

/// Global NoPE KV storage format (39 SWA layers always stay BF16 in fixed ring buffers).
pub const GlobalKvMode = enum(u8) {
    /// BF16 lossless teacher mode (`--kv-quant 16` / `off`): 1024 B/tok/layer at H_kv=2, D=128.
    bf16 = 0,
    /// Symmetric INT8 gs=16 (`--kv-quant 8`, default): 576 B/tok/layer -> 7,488 B/tok across 13 global layers.
    sym_i8_gs16 = 1,
    /// Affine 4-bit gs=64 (`--kv-quant 4`): 288 B/tok/layer -> 3,744 B/tok across 13 global layers.
    kv4_affine = 2,

    pub fn fromConfig(kv: kv_quant.KVQuantConfig) ?GlobalKvMode {
        return switch (kv.scheme) {
            .off => .bf16,
            .sym_i8 => if (kv.bits == 8 and kv.group_size == 16) .sym_i8_gs16 else null,
            .affine => if (kv.bits == 4 and kv.group_size == 64) .kv4_affine else null,
        };
    }

    pub fn ofModelConfig(mc: *const ModelConfig) ?GlobalKvMode {
        if (g_cfg.Config.ofPtr(mc)) |c| {
            if (c.kv_quant) |kv| return fromConfig(kv);
        }
        if (mc.overrides.kv_quant) |kv| return fromConfig(kv);
        return .sym_i8_gs16;
    }

    pub fn fromBits(kv_bits: u64) GlobalKvMode {
        return switch (kv_bits) {
            0, 16 => .bf16,
            4 => .kv4_affine,
            else => .sym_i8_gs16,
        };
    }

    pub fn toKvBits(self: GlobalKvMode) u64 {
        return switch (self) {
            .bf16 => 16,
            .sym_i8_gs16 => 8,
            .kv4_affine => 4,
        };
    }

    /// Bytes per token for ONE KV head (both K and V) at `head_dim` (128).
    /// - bf16:        2 * 128 * 2 = 512 B/head -> 1024 B/tok at H_kv=2
    /// - sym_i8_gs16: 2 * (128 + 8*2) = 288 B/head -> 576 B/tok at H_kv=2 (7,488 B/tok for 13 layers)
    /// - kv4_affine:  2 * (64 + 2*4) = 144 B/head -> 288 B/tok at H_kv=2 (3,744 B/tok for 13 layers)
    pub fn bytesPerKvHead(self: GlobalKvMode, head_dim: u32) u32 {
        return switch (self) {
            .bf16 => 2 * head_dim * 2,
            .sym_i8_gs16 => 2 * (head_dim + (head_dim / 16) * 2),
            .kv4_affine => 2 * ((head_dim / 2) + (head_dim / 64) * 4),
        };
    }

    pub fn rowBytes(self: GlobalKvMode, n_kv_heads: u32, head_dim: u32) u32 {
        return n_kv_heads * self.bytesPerKvHead(head_dim);
    }

    pub fn kernelMode(self: GlobalKvMode) i32 {
        return @intFromEnum(self);
    }
};

/// Forward output mode.
pub const Mode = enum(u8) {
    /// Return full `[1, 1, vocab]` (or `[T, vocab]` when all_logits) post-softcap logits.
    logits = 0,
    /// Skip `lm_head` and return `api.none` (chunked prefill).
    skip_head = 1,
    /// Return final normed hidden states `[T, hidden]` (before `lm_head`).
    hidden = 2,
    /// Return raw pre-softcap logits (hook for Wave 2C DFlash-2 / KLD diagnostics).
    raw_logits = 3,
};

/// Optional vision patch embeddings splice hook for Wave 2B (`glimmer_vision.zig`).
/// When `full_embeds` is set (`ctx != null`), forward uses it directly and bypasses
/// `embed_tokens + embed_norm`. When `patch_rows` is set with `positions`, vision rows
/// are spliced in after text `embed_tokens + embed_norm`.
pub const VisionInput = struct {
    full_embeds: Arr = api.none,
    patch_rows: Arr = api.none,
    positions: []const usize = &.{},
};

/// Optional layer-output tap hook for Wave 2C DFlash-2 (`[1, 13, 25, 37, 49]`).
/// Caller allocates `outputs` with `outputs.len >= layers.len` initialized to `api.none`;
/// forward fills each matching slot with a retained `[T, hidden]` BF16 tensor (caller frees).
pub const TapSpec = struct {
    layers: []const usize = &.{},
    outputs: []Arr = &.{},
};

/// Optional per-call forward options shared across single-request and grouped forwards.
pub const ForwardOpts = struct {
    mode: Mode = .logits,
    all_logits: bool = false,
    skip_softcap: bool = false,
    vision: ?VisionInput = null,
    taps: ?TapSpec = null,
};

pub fn bytes(a: Arr) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, api.size(a)) * @as(u64, api.itemsize(a));
}

pub fn rows(a: Arr, start: usize, end: usize) !Arr {
    const sh = api.getShape(a);
    if (sh.len != 2 or start >= end or end > @as(usize, @intCast(sh[0]))) return error.TensorShape;
    return api.slice(a, &.{ @intCast(start), 0 }, &.{ @intCast(end), sh[1] }, &.{ 1, 1 });
}

pub fn copyRows(dst: Arr, src: Arr, count: usize) !void {
    if (count == 0) return;
    const dsh = api.getShape(dst);
    const ssh = api.getShape(src);
    if (dsh.len != 2 or ssh.len != 2 or dsh[1] != ssh[1]) return error.TensorShape;
    if (count > @as(usize, @intCast(dsh[0])) or count > @as(usize, @intCast(ssh[0]))) return error.TensorShape;
    const sv = try rows(src, 0, count);
    defer api.free(sv);
    const dv = try rows(dst, 0, count);
    defer api.free(dv);
    try api.copyInto(dv, sv);
}

pub const CoreHookSigs = struct {
    pub const modelDeinit = fn (*ModelOpaque) void;
};

pub inline fn callCore(comptime name: []const u8, args: std.meta.ArgsTuple(@field(CoreHookSigs, name))) @typeInfo(@field(CoreHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_glimmer_forward_" ++ name, @field(CoreHookSigs, name), args);
}
