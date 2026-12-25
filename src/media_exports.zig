//! Media, Vision, and VisionQueue C-ABI exports (`sushi_media_*`) compiled exclusively
//! inside `media.o` (`src/media_unit.zig`).
//!
//! Every exported signature is comptime-checked against `media_call.Sigs`, and every shared
//! value-type layout is comptime-checked field-for-field via `media_types.assertIdenticalLayout`.
const std = @import("std");
const io_util = @import("io_util.zig");
const mlx = @import("tensor.zig");
const chat_mod = @import("text_chat.zig").chat;
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const unit_call = @import("unit_call.zig");
const ms = @import("media_state.zig");
const mt = @import("media_types.zig");
const media_call = @import("media_call.zig");
const request_media = @import("request_media.zig");
const vision = @import("vision.zig");
const vision_queue = @import("vision_queue.zig");

comptime {
    mt.verifyCompatibilityPredicates();

    mt.assertIdenticalLayout(mt.VisionEncoder, vision.VisionEncoder);
    mt.assertIdenticalLayout(mt.RequestMedia, request_media.RequestMedia);
    mt.assertIdenticalLayout(mt.WireMessages, request_media.WireMessages);

    // Mirrored constant parity across `media_types.zig` and `request_media.zig`.
    std.debug.assert(mt.MAX_DATA_URL_HEADER == request_media.MAX_DATA_URL_HEADER);
    std.debug.assert(mt.MAX_IMAGE_EDGE == request_media.MAX_IMAGE_EDGE);
    std.debug.assert(mt.MAX_IMAGE_PIXELS == request_media.MAX_IMAGE_PIXELS);
    std.debug.assert(mt.MAX_VIDEO_FRAMES == request_media.MAX_VIDEO_FRAMES);
    std.debug.assert(mt.MAX_REQUEST_VIDEO_FRAMES == request_media.MAX_REQUEST_VIDEO_FRAMES);
    std.debug.assert(mt.MAX_VIDEO_SOURCE_PIXELS == request_media.MAX_VIDEO_SOURCE_PIXELS);
    std.debug.assert(mt.MAX_VIDEO_OUTPUT_PIXELS == request_media.MAX_VIDEO_OUTPUT_PIXELS);
    std.debug.assert(mt.MAX_VIDEO_CONTAINER_BYTES == request_media.MAX_VIDEO_CONTAINER_BYTES);
    std.debug.assert(mt.MAX_VIDEO_FRAME_CACHE_BYTES == request_media.MAX_VIDEO_FRAME_CACHE_BYTES);
    std.debug.assert(mt.DEFAULT_VIDEO_CONTAINER_MAX_FRAMES == request_media.DEFAULT_VIDEO_CONTAINER_MAX_FRAMES);
    std.debug.assert(mt.VIDEO_EXTRACT_DEADLINE_MS == request_media.VIDEO_EXTRACT_DEADLINE_MS);
    std.debug.assert(mt.MIN_VIDEO_CONTAINER_GATE_BYTES == request_media.MIN_VIDEO_CONTAINER_GATE_BYTES);

    // Bidirectional parity: every exported fn must be declared in `media_call.Sigs`.
    for (std.meta.declarations(fns)) |decl_name| {
        if (!@hasDecl(media_call.Sigs, decl_name)) {
            @compileError("media_exports: fns." ++ decl_name ++ " missing from media_call.Sigs");
        }
    }
}

pub const fns = struct {
    pub fn readContentParts(
        allocator: std.mem.Allocator,
        media: *mt.RequestMedia,
        texts: *std.ArrayList([]const u8),
        parts: []const std.json.Value,
        vocab: mt.WireVocab,
        pos: mt.WirePos,
        vp: chat_mod.VisionPreproc,
    ) anyerror!mt.ReadContent {
        return request_media.readContentParts(allocator, @ptrCast(@alignCast(media)), texts, parts, vocab, pos, vp);
    }

    pub fn readOpenAiMessages(wire: *mt.WireMessages, items: []const std.json.Value, vp: chat_mod.VisionPreproc) anyerror!void {
        return request_media.readOpenAiMessages(@ptrCast(@alignCast(wire)), items, vp);
    }

    pub fn decodeImageUrlInto(allocator: std.mem.Allocator, list: *std.ArrayList(chat_mod.ImageData), url: []const u8, vp: chat_mod.VisionPreproc) ?[]const u8 {
        return request_media.decodeImageUrlInto(allocator, list, url, vp);
    }

    pub fn decodeEncodedImage(allocator: std.mem.Allocator, encoded: []const u8, config: *const model_mod.ModelConfig) ?chat_mod.ImageData {
        return request_media.decodeEncodedImage(allocator, encoded, config);
    }

    pub fn flattenMedia(allocator: std.mem.Allocator, messages: []const chat_mod.Message) anyerror!mt.FlatMedia {
        return request_media.flattenMedia(allocator, messages);
    }

    pub fn placeRequestMedia(allocator: std.mem.Allocator, target: mt.MediaTarget, messages: []const chat_mod.Message, flat: mt.FlatMedia, ids: []const u32) anyerror!mt.PlaceOutcome {
        return request_media.placeRequestMediaTarget(allocator, target, messages, flat, ids);
    }

    pub fn prepareRequestMedia(allocator: std.mem.Allocator, target: mt.MediaTarget, messages: []const chat_mod.Message, ids: *[]u32, ctx_limit: usize) anyerror!mt.MediaOutcome {
        return request_media.prepareRequestMediaTarget(allocator, target, messages, ids, ctx_limit);
    }

    pub fn visionPreprocFromConfig(config: *const model_mod.ModelConfig) chat_mod.VisionPreproc {
        return request_media.visionPreprocFromConfig(config);
    }

    pub fn visionEncodeBill(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) mt.EncodeBill {
        return request_media.visionEncodeBill(config, images, videos, rows);
    }

    pub fn visionEncodeBillBytes(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) u64 {
        return request_media.visionEncodeBillBytes(config, images, videos, rows);
    }

    pub fn mediaInputs(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData) mt.MediaInputs {
        return request_media.mediaInputs(config, images, videos);
    }

    pub fn towerFitFault(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize, available: u64) ?ms.MediaFault {
        return request_media.towerFitFault(config, images, videos, rows, available);
    }

    pub fn pastPlanRefusal(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData) ?ms.MediaFault {
        return request_media.pastPlanRefusal(config, images);
    }

    pub fn visionEncoder_init(allocator: std.mem.Allocator, config: model_mod.ModelConfig, weights: *model_weights.Weights) anyerror!mt.VisionEncoder {
        return mt.bitReinterpret(mt.VisionEncoder, try vision.VisionEncoder.init(allocator, config, weights));
    }

    pub fn visionInitDynamic(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model_mod.ModelConfig, attach_bytes: u64) anyerror!mt.VisionEncoder {
        return mt.bitReinterpret(mt.VisionEncoder, try vision.VisionEncoder.initDynamic(io_util.local(io), allocator, model_dir, config, attach_bytes));
    }

    pub fn visionAttach(self: *mt.VisionEncoder) anyerror!void {
        const impl: *vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.attachTower();
    }

    pub fn visionDetach(self: *mt.VisionEncoder) void {
        const impl: *vision.VisionEncoder = @ptrCast(@alignCast(self));
        impl.detachTower();
    }

    pub fn visionIsDynamic(self: *const mt.VisionEncoder) bool {
        const impl: *const vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.isDynamic();
    }

    pub fn visionIsAttached(self: *const mt.VisionEncoder) bool {
        const impl: *const vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.isAttached();
    }

    pub fn visionAttachBytes(self: *const mt.VisionEncoder) u64 {
        const impl: *const vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.attachBytes();
    }

    pub fn visionSetStaticLedger(self: *mt.VisionEncoder, ledger_ptr: ?*@import("billing/ledger.zig").Ledger) void {
        const impl: *vision.VisionEncoder = @ptrCast(@alignCast(self));
        impl.setStaticLedger(ledger_ptr);
    }

    pub fn visionEncoder_deinit(self: *mt.VisionEncoder) void {
        const impl: *vision.VisionEncoder = @ptrCast(@alignCast(self));
        impl.deinit();
    }

    pub fn visionEncoder_forwardPatches(self: *mt.VisionEncoder, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) anyerror!mlx.mlx_array {
        const impl: *vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.forwardPatches(patches, grid_h, grid_w);
    }

    pub fn visionEncoder_writesMedia(self: *const mt.VisionEncoder) bool {
        const impl: *const vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.writesMedia();
    }

    pub fn visionEncoder_forwardVideoPatches(self: *mt.VisionEncoder, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) anyerror!mlx.mlx_array {
        const impl: *vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.forwardVideoPatches(patches, grid_t, grid_h, grid_w);
    }

    pub fn visionEncoder_supportsVideo(self: *const mt.VisionEncoder) bool {
        const impl: *const vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.supportsVideo();
    }

    pub fn mediaEncode_begin(
        allocator: std.mem.Allocator,
        io: std.Io,
        vision_hooks: ms.VisionHooks,
        target: mt.EncodeTarget,
        d: *const mt.DeferredMedia,
        consumed_rows: usize,
        steps: mt.EncodeSteps,
    ) anyerror!*mt.MediaEncodeHandle {
        return vision_queue.createMediaEncode(.{ .allocator = allocator, .io = io_util.local(io), .vision = vision_hooks }, target, d, consumed_rows, steps);
    }

    pub fn mediaEncode_stepsLeft(handle: *const mt.MediaEncodeHandle) u32 {
        return vision_queue.mediaEncodeStepsLeft(handle);
    }

    pub fn mediaEncode_step(handle: *mt.MediaEncodeHandle) mt.EncodeStep {
        return vision_queue.mediaEncodeStep(handle);
    }

    pub fn mediaEncode_finish(handle: *mt.MediaEncodeHandle, refusal: *?ms.MediaRefusal) anyerror!mt.EncodedMedia {
        return vision_queue.mediaEncodeFinish(handle, refusal);
    }

    pub fn mediaEncode_end(handle: *mt.MediaEncodeHandle) void {
        vision_queue.destroyMediaEncode(handle);
    }
};

pub fn exportAll() void {
    unit_call.verifySigs(media_call.Sigs, fns);
    unit_call.exportAll("sushi_media_", fns);
}
