//! Cross-unit C-ABI client for `media.o` (`src/media_unit.zig`) under `-Dunits=true`.
//!
//! Deliberately imports ONLY lightweight type modules — NEVER `src/request_media.zig`,
//! `src/vision.zig`, `src/vision_queue.zig`, `src/vision_common.zig`, `stb`, or `webp` —
//! so editing media/vision/WebP implementation files never invalidates caller units' Zig caches.
//! Every signature in `Sigs` is comptime-checked against `media_exports.fns` via `unit_call.verifySigs`.
const std = @import("std");
const mlx = @import("tensor.zig");
const chat_mod = @import("text_chat.zig").chat;
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const unit_call = @import("unit_call.zig");
const ms = @import("media_state.zig");
const mt = @import("media_types.zig");

pub const Sigs = struct {
    // request_media
    pub const readContentParts = fn (std.mem.Allocator, *mt.RequestMedia, *std.ArrayList([]const u8), []const std.json.Value, mt.WireVocab, mt.WirePos, chat_mod.VisionPreproc) anyerror!mt.ReadContent;
    pub const readOpenAiMessages = fn (*mt.WireMessages, []const std.json.Value, chat_mod.VisionPreproc) anyerror!void;
    pub const decodeImageUrlInto = fn (std.mem.Allocator, *std.ArrayList(chat_mod.ImageData), []const u8, chat_mod.VisionPreproc) ?[]const u8;
    pub const decodeEncodedImage = fn (std.mem.Allocator, []const u8, *const model_mod.ModelConfig) ?chat_mod.ImageData;
    pub const flattenMedia = fn (std.mem.Allocator, []const chat_mod.Message) anyerror!mt.FlatMedia;
    pub const placeRequestMedia = fn (std.mem.Allocator, mt.MediaTarget, []const chat_mod.Message, mt.FlatMedia, []const u32) anyerror!mt.PlaceOutcome;
    pub const prepareRequestMedia = fn (std.mem.Allocator, mt.MediaTarget, []const chat_mod.Message, *[]u32, usize) anyerror!mt.MediaOutcome;
    pub const visionPreprocFromConfig = fn (*const model_mod.ModelConfig) chat_mod.VisionPreproc;
    pub const visionEncodeBill = fn (*const model_mod.ModelConfig, []const chat_mod.ImageData, []const chat_mod.VideoData, usize) mt.EncodeBill;
    pub const visionEncodeBillBytes = fn (*const model_mod.ModelConfig, []const chat_mod.ImageData, []const chat_mod.VideoData, usize) u64;
    pub const mediaInputs = fn (*const model_mod.ModelConfig, []const chat_mod.ImageData, []const chat_mod.VideoData) mt.MediaInputs;
    pub const towerFitFault = fn (*const model_mod.ModelConfig, []const chat_mod.ImageData, []const chat_mod.VideoData, usize, u64) ?ms.MediaFault;
    pub const pastPlanRefusal = fn (*const model_mod.ModelConfig, []const chat_mod.ImageData) ?ms.MediaFault;

    // vision.VisionEncoder
    pub const visionEncoder_init = fn (std.mem.Allocator, model_mod.ModelConfig, *model_weights.Weights) anyerror!mt.VisionEncoder;
    pub const visionInitDynamic = fn (std.Io, std.mem.Allocator, []const u8, model_mod.ModelConfig, u64) anyerror!mt.VisionEncoder;
    pub const visionAttach = fn (*mt.VisionEncoder) anyerror!void;
    pub const visionDetach = fn (*mt.VisionEncoder) void;
    pub const visionIsDynamic = fn (*const mt.VisionEncoder) bool;
    pub const visionIsAttached = fn (*const mt.VisionEncoder) bool;
    pub const visionAttachBytes = fn (*const mt.VisionEncoder) u64;
    pub const visionSetStaticLedger = fn (*mt.VisionEncoder, ?*@import("billing/ledger.zig").Ledger) void;
    pub const visionEncoder_deinit = fn (*mt.VisionEncoder) void;
    pub const visionEncoder_forwardPatches = fn (*mt.VisionEncoder, mlx.mlx_array, u32, u32) anyerror!mlx.mlx_array;
    pub const visionEncoder_writesMedia = fn (*const mt.VisionEncoder) bool;
    pub const visionEncoder_forwardVideoPatches = fn (*mt.VisionEncoder, mlx.mlx_array, u32, u32, u32) anyerror!mlx.mlx_array;
    pub const visionEncoder_supportsVideo = fn (*const mt.VisionEncoder) bool;

    // vision_queue.MediaEncode (`std.Io` passed directly so `unit_call.Export` rebinds it via `io_util.local`)
    pub const mediaEncode_begin = fn (std.mem.Allocator, std.Io, ms.VisionHooks, mt.EncodeTarget, *const mt.DeferredMedia, usize, mt.EncodeSteps) anyerror!*mt.MediaEncodeHandle;
    pub const mediaEncode_stepsLeft = fn (*const mt.MediaEncodeHandle) u32;
    pub const mediaEncode_step = fn (*mt.MediaEncodeHandle) mt.EncodeStep;
    pub const mediaEncode_finish = fn (*mt.MediaEncodeHandle, *?ms.MediaRefusal) anyerror!mt.EncodedMedia;
    pub const mediaEncode_end = fn (*mt.MediaEncodeHandle) void;
};

inline fn call(comptime name: []const u8, args: std.meta.ArgsTuple(@field(Sigs, name))) @typeInfo(@field(Sigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_media_" ++ name, @field(Sigs, name), args);
}

pub fn readContentParts(
    allocator: std.mem.Allocator,
    media: *mt.RequestMedia,
    texts: *std.ArrayList([]const u8),
    parts: []const std.json.Value,
    vocab: mt.WireVocab,
    pos: mt.WirePos,
    vp: chat_mod.VisionPreproc,
) anyerror!mt.ReadContent {
    return call("readContentParts", .{ allocator, media, texts, parts, vocab, pos, vp });
}

pub fn readOpenAiMessages(wire: *mt.WireMessages, items: []const std.json.Value, vp: chat_mod.VisionPreproc) anyerror!void {
    return call("readOpenAiMessages", .{ wire, items, vp });
}

pub fn decodeImageUrlInto(allocator: std.mem.Allocator, list: *std.ArrayList(chat_mod.ImageData), url: []const u8, vp: chat_mod.VisionPreproc) ?[]const u8 {
    return call("decodeImageUrlInto", .{ allocator, list, url, vp });
}

pub fn decodeEncodedImage(allocator: std.mem.Allocator, encoded: []const u8, config: *const model_mod.ModelConfig) ?chat_mod.ImageData {
    return call("decodeEncodedImage", .{ allocator, encoded, config });
}

pub fn flattenMedia(allocator: std.mem.Allocator, messages: []const chat_mod.Message) anyerror!mt.FlatMedia {
    return call("flattenMedia", .{ allocator, messages });
}

pub fn placeRequestMedia(allocator: std.mem.Allocator, target: mt.MediaTarget, messages: []const chat_mod.Message, flat: mt.FlatMedia, ids: []const u32) anyerror!mt.PlaceOutcome {
    return call("placeRequestMedia", .{ allocator, target, messages, flat, ids });
}

pub fn prepareRequestMedia(allocator: std.mem.Allocator, target: mt.MediaTarget, messages: []const chat_mod.Message, ids: *[]u32, ctx_limit: usize) anyerror!mt.MediaOutcome {
    return call("prepareRequestMedia", .{ allocator, target, messages, ids, ctx_limit });
}

pub fn visionPreprocFromConfig(config: *const model_mod.ModelConfig) chat_mod.VisionPreproc {
    return call("visionPreprocFromConfig", .{config});
}

pub fn visionEncodeBill(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) mt.EncodeBill {
    return call("visionEncodeBill", .{ config, images, videos, rows });
}

pub fn visionEncodeBillBytes(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) u64 {
    return call("visionEncodeBillBytes", .{ config, images, videos, rows });
}

pub fn mediaInputs(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData) mt.MediaInputs {
    return call("mediaInputs", .{ config, images, videos });
}

pub fn towerFitFault(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize, available: u64) ?ms.MediaFault {
    return call("towerFitFault", .{ config, images, videos, rows, available });
}

pub fn pastPlanRefusal(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData) ?ms.MediaFault {
    return call("pastPlanRefusal", .{ config, images });
}

pub fn visionEncoderInit(allocator: std.mem.Allocator, config: model_mod.ModelConfig, weights: *model_weights.Weights) anyerror!mt.VisionEncoder {
    return call("visionEncoder_init", .{ allocator, config, weights });
}

pub fn visionInitDynamic(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model_mod.ModelConfig, attach_bytes: u64) anyerror!mt.VisionEncoder {
    return call("visionInitDynamic", .{ io, allocator, model_dir, config, attach_bytes });
}

pub fn visionAttach(self: *mt.VisionEncoder) anyerror!void {
    return call("visionAttach", .{self});
}

pub fn visionDetach(self: *mt.VisionEncoder) void {
    return call("visionDetach", .{self});
}

pub fn visionIsDynamic(self: *const mt.VisionEncoder) bool {
    return call("visionIsDynamic", .{self});
}

pub fn visionIsAttached(self: *const mt.VisionEncoder) bool {
    return call("visionIsAttached", .{self});
}

pub fn visionAttachBytes(self: *const mt.VisionEncoder) u64 {
    return call("visionAttachBytes", .{self});
}

pub fn visionSetStaticLedger(self: *mt.VisionEncoder, ledger_ptr: ?*@import("billing/ledger.zig").Ledger) void {
    return call("visionSetStaticLedger", .{ self, ledger_ptr });
}

pub fn visionEncoderDeinit(self: *mt.VisionEncoder) void {
    return call("visionEncoder_deinit", .{self});
}

pub fn visionEncoderForwardPatches(self: *mt.VisionEncoder, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) anyerror!mlx.mlx_array {
    return call("visionEncoder_forwardPatches", .{ self, patches, grid_h, grid_w });
}

pub fn visionEncoderWritesMedia(self: *const mt.VisionEncoder) bool {
    return call("visionEncoder_writesMedia", .{self});
}

pub fn visionEncoderForwardVideoPatches(self: *mt.VisionEncoder, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) anyerror!mlx.mlx_array {
    return call("visionEncoder_forwardVideoPatches", .{ self, patches, grid_t, grid_h, grid_w });
}

pub fn visionEncoderSupportsVideo(self: *const mt.VisionEncoder) bool {
    return call("visionEncoder_supportsVideo", .{self});
}

pub fn mediaEncodeBegin(
    allocator: std.mem.Allocator,
    io: std.Io,
    vision: ms.VisionHooks,
    target: mt.EncodeTarget,
    d: *const mt.DeferredMedia,
    consumed_rows: usize,
    steps: mt.EncodeSteps,
) anyerror!*mt.MediaEncodeHandle {
    return call("mediaEncode_begin", .{ allocator, io, vision, target, d, consumed_rows, steps });
}

pub fn mediaEncodeStepsLeft(handle: *const mt.MediaEncodeHandle) u32 {
    return call("mediaEncode_stepsLeft", .{handle});
}

pub fn mediaEncodeStep(handle: *mt.MediaEncodeHandle) mt.EncodeStep {
    return call("mediaEncode_step", .{handle});
}

pub fn mediaEncodeFinish(handle: *mt.MediaEncodeHandle, refusal: *?ms.MediaRefusal) anyerror!mt.EncodedMedia {
    return call("mediaEncode_finish", .{ handle, refusal });
}

pub fn mediaEncodeEnd(handle: *mt.MediaEncodeHandle) void {
    return call("mediaEncode_end", .{handle});
}
