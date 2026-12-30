//! Lightweight types, layouts, and cross-unit dispatch facade for `media.o`
//! (`request_media.zig`, `vision.zig`, `vision_queue.zig`, and `src/webp/**`).
//!
//! Kept strictly free of `@import("request_media.zig")`, `@import("vision.zig")`,
//! `@import("vision_queue.zig")`, `@import("vision_common.zig")`, `stb`, `webp`,
//! `model_registry.zig`, `scheduler/*`, and `billing/root.zig` so callers (`host.o`,
//! `engine.o`, per-arch `.o` units) never compile or cache-watch media implementation files.
//!
//! Under `-Dunits=true` (`unit_split.call_media_extern`), runtime functions route via C-ABI
//! `sushi_media_*` symbols into `media.o`. Under `-Dunits=false`, tests, and inside `media.o`,
//! they call `@import("module_root").media_backend.*` directly with zero overhead.
const std = @import("std");
const build_options = @import("build_options");
const mlx = @import("tensor.zig");
const chat_mod = @import("text_chat.zig").chat;
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const prefix_cache_mod = @import("prefix_cache_client.zig");
const arch_media = @import("arch/media.zig");
const arch_handle = @import("arch/handle.zig");
const split = @import("unit_split.zig");
const ms = @import("media_state.zig");
const media_call = @import("media_call.zig");
const vision_emb_cache = @import("vision_emb_cache.zig");

pub const decode_workers = ms.decode_workers;
pub const decode_window_max_bytes = ms.decode_window_max_bytes;
pub const orphan_vision_cap = ms.orphan_vision_cap;
pub const vision_headroom_error = ms.vision_headroom_error;
pub const image_undecodable_error = ms.image_undecodable_error;
pub const encode_cancelled_error = ms.encode_cancelled_error;
pub const MAX_CONCURRENT_DECODE_BYTES = ms.MAX_CONCURRENT_DECODE_BYTES;
pub const MAX_CONCURRENT_KEY_WINDOWS = ms.MAX_CONCURRENT_KEY_WINDOWS;
pub const MediaFault = ms.MediaFault;
pub const MediaRefusal = ms.MediaRefusal;
pub const VisionHooks = ms.VisionHooks;
pub const VisionEncodeAvailableFn = ms.VisionEncodeAvailableFn;
pub const VisionImageDecodeFn = ms.VisionImageDecodeFn;
pub const VisionEncodeBillFn = ms.VisionEncodeBillFn;
pub const VisionFitFaultFn = ms.VisionFitFaultFn;
pub const DecodeGate = ms.DecodeGate;
pub const KeyWindowGate = ms.KeyWindowGate;
pub const RetainedDecodedBudget = ms.RetainedDecodedBudget;
pub const SharedState = ms.SharedState;
pub const state_cell = ms.state_cell;
pub const shared = ms.shared;

pub const MAX_DATA_URL_HEADER: usize = 256;
pub const MAX_IMAGE_EDGE: u32 = 16384;
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;

pub fn imageDimsWithinCap(w: u32, h: u32) bool {
    if (w == 0 or h == 0 or w > MAX_IMAGE_EDGE or h > MAX_IMAGE_EDGE) return false;
    return @as(u64, w) * @as(u64, h) <= MAX_IMAGE_PIXELS;
}

/// Decoded RGB8 as the one lossless file the image decode reads that is only a header and a copy (an uncompressed
/// top-down BMP), so pixels that arrive decoded take the path of an encoded upload.
pub fn bmpOfRgb(allocator: std.mem.Allocator, rgb: []const u8, w: u32, h: u32) ![]u8 {
    if (!imageDimsWithinCap(w, h) or rgb.len != @as(usize, w) * h * 3) return error.InvalidImage;
    const header = 54;
    const row = @as(usize, w) * 3;
    const stride = std.mem.alignForward(usize, row, 4);
    const out = try allocator.alloc(u8, header + stride * h);
    @memset(out[0..header], 0);
    out[0..2].* = "BM".*;
    std.mem.writeInt(u32, out[2..6], @intCast(out.len), .little);
    std.mem.writeInt(u32, out[10..14], header, .little);
    std.mem.writeInt(u32, out[14..18], 40, .little);
    std.mem.writeInt(i32, out[18..22], @intCast(w), .little);
    std.mem.writeInt(i32, out[22..26], -@as(i32, @intCast(h)), .little); // negative: top row first
    std.mem.writeInt(u16, out[26..28], 1, .little);
    std.mem.writeInt(u16, out[28..30], 24, .little);
    for (0..h) |y| {
        const dst = out[header + y * stride ..][0..stride];
        swapRedBlue(dst[0..row], rgb[y * row ..][0..row]);
        @memset(dst[row..], 0);
    }
    return out;
}

fn swapRedBlue(noalias dst: []u8, noalias src: []const u8) void {
    const lanes = 48;
    const swap: @Vector(lanes, i32) = comptime blk: {
        var m: [lanes]i32 = undefined;
        for (&m, 0..) |*v, i| v.* = i - i % 3 + (2 - i % 3);
        break :blk m;
    };
    var i: usize = 0;
    while (i + lanes <= src.len) : (i += lanes) {
        const v: @Vector(lanes, u8) = src[i..][0..lanes].*;
        dst[i..][0..lanes].* = @shuffle(u8, v, undefined, swap);
    }
    while (i < src.len) : (i += 3) dst[i..][0..3].* = .{ src[i + 2], src[i + 1], src[i] };
}

pub const MAX_VIDEO_FRAMES: usize = 256;
pub const MAX_REQUEST_VIDEO_FRAMES: usize = 256;
pub const MAX_VIDEO_SOURCE_PIXELS: u64 = 256 * 1024 * 1024;
pub const MAX_VIDEO_OUTPUT_PIXELS: u64 = 32 * 1024 * 1024;
pub const MAX_VIDEO_CONTAINER_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_VIDEO_FRAME_CACHE_BYTES: u64 = 64 * 1024 * 1024;
pub const DEFAULT_VIDEO_CONTAINER_MAX_FRAMES: u32 = 32;
pub const VIDEO_EXTRACT_DEADLINE_MS: u64 = 60_000;
pub const MIN_VIDEO_CONTAINER_GATE_BYTES: u64 = 256 * 1024 * 1024;

inline fn localMedia() type {
    return @import("module_root").media_backend;
}

/// Comptime-verified value reinterpretation between layout-identical facade and impl structs.
pub inline fn bitReinterpret(comptime Dst: type, src: anytype) Dst {
    comptime assertIdenticalLayout(@TypeOf(src), Dst);
    var out: Dst = undefined;
    @memcpy(std.mem.asBytes(&out), std.mem.asBytes(&src));
    return out;
}

fn sentinelsMatch(comptime Child: type, comptime a_ptr: ?*const anyopaque, comptime b_ptr: ?*const anyopaque) bool {
    if (a_ptr == null and b_ptr == null) return true;
    if (a_ptr == null or b_ptr == null) return false;
    const a_val: Child = @as(*const Child, @ptrCast(@alignCast(a_ptr.?))).*;
    const b_val: Child = @as(*const Child, @ptrCast(@alignCast(b_ptr.?))).*;
    return std.meta.eql(a_val, b_val);
}

/// Comptime structural ABI compatibility predicate for mirrored Media cross-unit types.
pub fn isCompatibleType(comptime A: type, comptime B: type) bool {
    if (A == B) return true;
    const ta = @typeInfo(A);
    const tb = @typeInfo(B);
    if (@backingInt(ta) != @backingInt(tb)) return false;
    if (ta == .@"fn") {
        const af = ta.@"fn";
        const bf = tb.@"fn";
        if (!std.meta.eql(af.attrs, bf.attrs) or af.param_types.len != bf.param_types.len) return false;
        inline for (af.param_types, bf.param_types) |pa, pb| {
            if ((pa == null) != (pb == null)) return false;
            if (pa != null and !isCompatibleType(pa.?, pb.?)) return false;
        }
        if ((af.return_type == null) != (bf.return_type == null)) return false;
        return af.return_type == null or isCompatibleType(af.return_type.?, bf.return_type.?);
    }
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    return switch (ta) {
        .@"struct" => hasIdenticalLayout(A, B),
        .@"enum" => |ae| blk: {
            const be = tb.@"enum";
            if (ae.mode != be.mode or ae.tag_type != be.tag_type) break :blk false;
            if (ae.field_names.len != be.field_names.len) break :blk false;
            inline for (ae.field_names, ae.field_values, be.field_names, be.field_values) |an, av, bn, bv| {
                if (!std.mem.eql(u8, an, bn) or av != bv) break :blk false;
            }
            break :blk true;
        },
        .@"union" => |au| blk: {
            const bu = tb.@"union";
            if (au.layout != bu.layout) break :blk false;
            if (au.layout == .@"packed" and (@bitSizeOf(A) != @bitSizeOf(B) or au.backing_integer != bu.backing_integer)) break :blk false;
            if ((au.tag_type == null) != (bu.tag_type == null)) break :blk false;
            if (au.tag_type != null and !isCompatibleType(au.tag_type.?, bu.tag_type.?)) break :blk false;
            if (au.field_names.len != bu.field_names.len) break :blk false;
            inline for (au.field_names, au.field_types, au.field_attrs, bu.field_names, bu.field_types, bu.field_attrs) |an, at, aa, bn, bt, ba| {
                if (!std.mem.eql(u8, an, bn)) break :blk false;
                const a_align = aa.@"align" orelse @alignOf(at);
                const b_align = ba.@"align" orelse @alignOf(bt);
                if (a_align != b_align) break :blk false;
                if (@sizeOf(at) != @sizeOf(bt) or @alignOf(at) != @alignOf(bt)) break :blk false;
                if (!isCompatibleType(at, bt)) break :blk false;
            }
            break :blk true;
        },
        .array => |aa| blk: {
            const ba = tb.array;
            if (aa.len != ba.len) break :blk false;
            if (!isCompatibleType(aa.child, ba.child)) break :blk false;
            if ((aa.sentinel_ptr == null) != (ba.sentinel_ptr == null)) break :blk false;
            if (aa.sentinel_ptr != null and aa.child != ba.child) break :blk false;
            break :blk sentinelsMatch(aa.child, aa.sentinel_ptr, ba.sentinel_ptr);
        },
        .optional => |ao| isCompatibleType(ao.child, tb.optional.child),
        .pointer => |ap| blk: {
            const bp = tb.pointer;
            if (ap.size != bp.size or !std.meta.eql(ap.attrs, bp.attrs)) break :blk false;
            if ((ap.sentinel_ptr == null) != (bp.sentinel_ptr == null)) break :blk false;
            if (ap.sentinel_ptr != null) {
                if (ap.child != bp.child) break :blk false;
                break :blk sentinelsMatch(ap.child, ap.sentinel_ptr, bp.sentinel_ptr);
            }
            if (isCompatibleType(ap.child, bp.child)) break :blk true;
            if (ap.size == .one) {
                const ca = @typeInfo(ap.child);
                const cb = @typeInfo(bp.child);
                const opaque_struct_pair = (ca == .@"opaque" and (cb == .@"struct" or cb == .@"opaque")) or
                    (cb == .@"opaque" and ca == .@"struct");
                if (opaque_struct_pair) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

pub fn hasIdenticalLayout(comptime A: type, comptime B: type) bool {
    if (@typeInfo(A) != .@"struct" or @typeInfo(B) != .@"struct") return false;
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) return false;
    const ai = @typeInfo(A).@"struct";
    const bi = @typeInfo(B).@"struct";
    if (ai.layout != bi.layout or ai.is_tuple != bi.is_tuple) return false;
    if (ai.layout == .@"packed" and (@bitSizeOf(A) != @bitSizeOf(B) or ai.backing_integer != bi.backing_integer)) return false;
    if (ai.field_names.len != bi.field_names.len) return false;
    inline for (ai.field_names, ai.field_types, ai.field_attrs, bi.field_names, bi.field_types, bi.field_attrs) |a_name, a_type, a_attr, b_name, b_type, b_attr| {
        if (!std.mem.eql(u8, a_name, b_name)) return false;
        if (a_attr.@"comptime" != b_attr.@"comptime") return false;
        if (!a_attr.@"comptime") {
            const a_align = a_attr.@"align" orelse @alignOf(a_type);
            const b_align = b_attr.@"align" orelse @alignOf(b_type);
            if (a_align != b_align) return false;
            if (ai.layout == .@"packed") {
                if (@bitSizeOf(a_type) != @bitSizeOf(b_type)) return false;
                if (@bitOffsetOf(A, a_name) != @bitOffsetOf(B, b_name)) return false;
            } else {
                if (@sizeOf(a_type) != @sizeOf(b_type) or @alignOf(a_type) != @alignOf(b_type)) return false;
                if (@offsetOf(A, a_name) != @offsetOf(B, b_name)) return false;
            }
        }
        if (!isCompatibleType(a_type, b_type)) return false;
    }
    return true;
}

/// Verifies at comptime that two struct types have identical ABI layout.
pub fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    if (!hasIdenticalLayout(A, B)) {
        @compileError("media ABI layout mismatch: " ++ @typeName(A) ++ " vs " ++ @typeName(B));
    }
}

pub fn verifyCompatibilityPredicates() void {
    const AutoA = struct { a: u32, b: u32 };
    const AutoB = struct { a: u32, b: u32 };
    const ExternA = extern struct { a: u32, b: u32 };
    const TupleA = struct { u32, u32 };
    const NamedTuple = struct { @"0": u32, @"1": u32 };
    const PackedU16 = packed struct(u16) { a: u8, b: u8 };
    const PackedI16 = packed struct(i16) { a: u8, b: u8 };
    const Align4 = struct { a: u32 align(4), b: u32 };
    const Align8 = struct { a: u32 align(8), b: u32 };
    const OpaqueHandle = opaque {};
    const UnionA = union(enum) { unloaded, resident: AutoA, dynamic: *OpaqueHandle };
    const UnionB = union(enum) { unloaded, resident: AutoB, dynamic: *AutoA };
    const UnionSwap = union(enum) { unloaded, dynamic: *OpaqueHandle, resident: AutoA };
    const UnionConst = union(enum) { unloaded, resident: AutoA, dynamic: *const OpaqueHandle };

    std.debug.assert(isCompatibleType(AutoA, AutoB));
    std.debug.assert(hasIdenticalLayout(AutoA, AutoB));
    std.debug.assert(isCompatibleType(*OpaqueHandle, *AutoA));
    std.debug.assert(isCompatibleType(UnionA, UnionB));
    std.debug.assert(!isCompatibleType(UnionA, UnionSwap));
    std.debug.assert(!isCompatibleType(UnionA, UnionConst));
    std.debug.assert(!isCompatibleType(*u8, *const u8));
    std.debug.assert(!isCompatibleType([*:0]const u8, [*]const u8));
    std.debug.assert(!isCompatibleType([4:0]u8, [4:1]u8));
    std.debug.assert(!isCompatibleType(AutoA, ExternA));
    std.debug.assert(!isCompatibleType(TupleA, NamedTuple));
    std.debug.assert(!hasIdenticalLayout(PackedU16, PackedI16));
    std.debug.assert(!isCompatibleType(Align4, Align8));
}

/// Where a request body keeps the message a media fault belongs to (`messages[3]`, `input[1]`).
pub const WirePos = struct { list: []const u8, index: usize };

pub const WireVocab = enum { openai, anthropic };

/// One message's content array read in order.
pub const ReadContent = struct {
    text: []const u8 = "",
    images: ?[]const chat_mod.ImageData = null,
    videos: ?[]const chat_mod.VideoData = null,
    audio: ?[]const chat_mod.AudioData = null,
    media_parts: ?[]const chat_mod.MediaPart = null,
};

pub const ImageDetailParse = union(enum) {
    ok: chat_mod.ImageDetail,
    invalid: []const u8,
};

pub const invalid_image_detail_reason = "image_url.detail must be \"low\", \"high\", or \"auto\"";

pub fn imageDecodeFault(pos: WirePos, reason: []const u8) MediaFault {
    return MediaFault.init(false, "{s}[{d}]: image could not be decoded: {s}", .{ pos.list, pos.index, reason });
}

pub fn imageCountFault(n_images: usize) MediaFault {
    return MediaFault.init(false, "the request carries {d} images; at most {d} are accepted", .{ n_images, chat_mod.MAX_REQUEST_IMAGES });
}

pub fn mediaBuffer(item: anytype) []const u8 {
    return switch (@TypeOf(item)) {
        chat_mod.ImageData, chat_mod.VideoData => item.pixels,
        chat_mod.AudioData => item.samples,
        else => @compileError("MediaBag holds only ImageData, VideoData or AudioData"),
    };
}

/// One modality's decoded entries, grouped per message.
pub fn MediaBag(comptime T: type) type {
    return struct {
        const Self = @This();
        lists: std.ArrayList(std.ArrayList(T)) = .empty,

        pub fn open(self: *Self, allocator: std.mem.Allocator) !usize {
            try self.lists.append(allocator, .empty);
            return self.lists.items.len - 1;
        }

        pub fn at(self: *Self, slot: usize) *std.ArrayList(T) {
            return &self.lists.items[slot];
        }

        pub fn slice(self: *Self, slot: usize) ?[]const T {
            const l = self.lists.items[slot];
            return if (l.items.len == 0) null else l.items;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.lists.items) |*l| {
                for (l.items) |item| allocator.free(mediaBuffer(item));
                l.deinit(allocator);
            }
            self.lists.deinit(allocator);
        }
    };
}

/// Every image / video / audio buffer decoded out of ONE request body, owned in ONE place.
pub const RequestMedia = struct {
    allocator: std.mem.Allocator,
    image_bag: MediaBag(chat_mod.ImageData) = .{},
    video_bag: MediaBag(chat_mod.VideoData) = .{},
    audio_bag: MediaBag(chat_mod.AudioData) = .{},
    part_lists: std.ArrayList([]chat_mod.MediaPart) = .empty,
    n_images: usize = 0,
    n_video_frames: usize = 0,
    video_output_pixels: u64 = 0,
    fault: ?MediaFault = null,
    accepts_audio: bool = false,

    pub fn init(allocator: std.mem.Allocator) RequestMedia {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *RequestMedia) void {
        self.image_bag.deinit(self.allocator);
        self.video_bag.deinit(self.allocator);
        self.audio_bag.deinit(self.allocator);
        for (self.part_lists.items) |l| self.allocator.free(l);
        self.part_lists.deinit(self.allocator);
    }

    /// The body's media refusal, if any; too many images outranks a decode failure.
    pub fn refusal(self: *const RequestMedia) ?MediaFault {
        if (self.n_images > chat_mod.MAX_REQUEST_IMAGES) return imageCountFault(self.n_images);
        return self.fault;
    }

    pub fn ownParts(self: *RequestMedia, list: *std.ArrayList(chat_mod.MediaPart)) !?[]const chat_mod.MediaPart {
        if (list.items.len == 0) return null;
        try self.part_lists.ensureUnusedCapacity(self.allocator, 1);
        const owned = try list.toOwnedSlice(self.allocator);
        self.part_lists.appendAssumeCapacity(owned);
        return owned;
    }

    pub fn openImages(self: *RequestMedia) !usize {
        return self.image_bag.open(self.allocator);
    }
    pub fn images(self: *RequestMedia, slot: usize) *std.ArrayList(chat_mod.ImageData) {
        return self.image_bag.at(slot);
    }
    pub fn imagesSlice(self: *RequestMedia, slot: usize) ?[]const chat_mod.ImageData {
        return self.image_bag.slice(slot);
    }

    pub fn openVideos(self: *RequestMedia) !usize {
        return self.video_bag.open(self.allocator);
    }
    pub fn videos(self: *RequestMedia, slot: usize) *std.ArrayList(chat_mod.VideoData) {
        return self.video_bag.at(slot);
    }
    pub fn videosSlice(self: *RequestMedia, slot: usize) ?[]const chat_mod.VideoData {
        return self.video_bag.slice(slot);
    }

    pub fn openAudio(self: *RequestMedia) !usize {
        return self.audio_bag.open(self.allocator);
    }
    pub fn audio(self: *RequestMedia, slot: usize) *std.ArrayList(chat_mod.AudioData) {
        return self.audio_bag.at(slot);
    }
    pub fn audioSlice(self: *RequestMedia, slot: usize) ?[]const chat_mod.AudioData {
        return self.audio_bag.slice(slot);
    }
};

/// A request body's messages and every buffer they borrow, owned in one place.
pub const WireMessages = struct {
    allocator: std.mem.Allocator,
    messages: std.ArrayList(chat_mod.Message) = .empty,
    media: RequestMedia,
    tool_call_lists: std.ArrayList([]const chat_mod.ToolCall) = .empty,
    texts: std.ArrayList([]const u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) WireMessages {
        return .{ .allocator = allocator, .media = RequestMedia.init(allocator) };
    }

    pub fn push(self: *WireMessages, msg: chat_mod.Message) !void {
        if (msg.carriesNothing()) return;
        try self.messages.append(self.allocator, msg);
    }

    pub fn deinit(self: *WireMessages) void {
        for (self.tool_call_lists.items) |tcs| self.allocator.free(tcs);
        self.tool_call_lists.deinit(self.allocator);
        for (self.texts.items) |s| self.allocator.free(s);
        self.texts.deinit(self.allocator);
        self.media.deinit();
        self.messages.deinit(self.allocator);
    }
};

/// Every message's images and videos in prompt placeholder order.
pub const FlatMedia = struct {
    images: []chat_mod.ImageData,
    videos: []chat_mod.VideoData,
    order: []chat_mod.MediaPart.Kind,
    has_audio: bool,

    pub fn deinit(self: *FlatMedia, allocator: std.mem.Allocator) void {
        allocator.free(self.images);
        allocator.free(self.videos);
        allocator.free(self.order);
    }
};

pub const PlacedMedia = chat_mod.PlacedMedia;

pub const MediaPlacement = struct {
    ids: []u32,
    items: []PlacedMedia,
    rows: usize,

    pub fn deinit(self: *MediaPlacement, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
        allocator.free(self.items);
    }
};

pub const PlaceOutcome = union(enum) {
    placed: MediaPlacement,
    refused: MediaFault,
};

pub const EncodeBill = struct {
    bytes: u64,
    largest_group_patches: u64,
};

pub const MediaInputs = struct {
    worst: u64,
    input_bytes: u64,
};

/// Narrow view of `LoadedModel` needed for media placement and preparation (keeps `media.o`
/// free of `model_registry.zig` and `scheduler/*`).
pub const MediaTarget = struct {
    config: *const model_mod.ModelConfig,
    tokenizer: ?*const tokenizer_mod.Tokenizer = null,
    has_vision_encoder: bool = false,
    /// Layout-compatible view of the loaded model's vision encoder (for its embedding cache); null without one.
    vision_encoder: ?*const VisionEncoder = null,

    pub fn from(lm: anytype) MediaTarget {
        const T = @TypeOf(lm);
        if (T == MediaTarget) return lm;
        if (T == *MediaTarget or T == *const MediaTarget) return lm.*;
        return .{
            .config = lm.config.?,
            .tokenizer = lm.tokenizer,
            .has_vision_encoder = lm.vision_encoder != null,
            .vision_encoder = if (lm.vision_encoder) |ve| @ptrCast(@alignCast(ve)) else null,
        };
    }
};

/// One media block of the prompt, in prompt order: the soft-token rows it takes from the encoded array.
pub const MediaBlock = struct { kind: chat_mod.MediaPart.Kind, rows: usize };

/// Frees pixels decoded while keying a request's media.
pub fn freeDecodedImages(allocator: std.mem.Allocator, decoded: []?chat_mod.ImageData) void {
    for (decoded) |entry| if (entry) |img| allocator.free(img.pixels);
    if (decoded.len != 0) allocator.free(decoded);
}

/// Retained decoded pixels from keying plus their byte reservation in `retained_decoded_budget`.
pub const RetainedDecoded = struct {
    images: []?chat_mod.ImageData = &.{},
    budget_bytes: u64 = 0,

    pub fn deinit(self: *RetainedDecoded, allocator: std.mem.Allocator) void {
        freeDecodedImages(allocator, self.images);
        self.images = &.{};
        if (self.budget_bytes != 0) {
            ms.shared().retained_decoded_budget.release(self.budget_bytes);
            self.budget_bytes = 0;
        }
    }
};

/// A request's media, encoded on the inference thread once prefix restore fixes which blocks remain.
pub const DeferredMedia = struct {
    allocator: std.mem.Allocator,
    images: []const chat_mod.ImageData,
    videos: []const chat_mod.VideoData,
    blocks: []const MediaBlock,
    /// Decoded pixels kept from keying when the request's images fit one decode window; parallel to `images`.
    decoded: []?chat_mod.ImageData = &.{},
    /// Bytes reserved against `media_state.shared().retained_decoded_budget` for `decoded`.
    decoded_budget_bytes: u64 = 0,
    decode_ns: u64 = 0,

    pub fn releaseDecoded(self: *DeferredMedia) void {
        freeDecodedImages(self.allocator, self.decoded);
        self.decoded = &.{};
        if (self.decoded_budget_bytes != 0) {
            ms.shared().retained_decoded_budget.release(self.decoded_budget_bytes);
            self.decoded_budget_bytes = 0;
        }
    }

    pub fn deinit(self: *DeferredMedia) void {
        const allocator = self.allocator;
        self.releaseDecoded();
        allocator.free(self.images);
        allocator.free(self.videos);
        allocator.free(self.blocks);
        allocator.destroy(self);
    }
};

/// What a request's media hands its slot. Whatever the slot has not taken is freed by `deinit`.
pub const PreparedMedia = struct {
    deferred: ?*DeferredMedia = null,
    chain: []const prefix_cache_mod.MediaSpan = &.{},
    owned_tiles: [][]u8 = &.{},

    pub fn deinit(self: *PreparedMedia, allocator: std.mem.Allocator) void {
        if (self.deferred) |d| d.deinit();
        for (self.owned_tiles) |b| allocator.free(b);
        allocator.free(self.owned_tiles);
        allocator.free(self.chain);
        self.* = .{};
    }
};

pub const MediaOutcome = union(enum) {
    ready: PreparedMedia,
    refused: MediaFault,
};

/// What a restored prefix lets the encode leave out.
pub const MediaSkip = struct { blocks: usize = 0, images: usize = 0, videos: usize = 0, rows: usize = 0 };

/// Leading blocks whose every soft-token row lies inside the restored prefix (`consumed_rows` placeholders).
pub fn skippedMedia(blocks: []const MediaBlock, consumed_rows: usize) MediaSkip {
    var skip: MediaSkip = .{};
    for (blocks) |b| {
        if (skip.rows + b.rows > consumed_rows) break;
        skip.rows += b.rows;
        skip.blocks += 1;
        switch (b.kind) {
            .image => skip.images += 1,
            .video => skip.videos += 1,
        }
    }
    return skip;
}

pub const EncodedMedia = struct { embeddings: ?mlx.mlx_array, skipped_rows: usize };

pub const EncodeSteps = struct {
    cancel: ?*const std.atomic.Value(bool) = null,
};

pub const EncodeStep = enum { more, done };

/// Tests-only override for `freeVisionArray` (dead-code eliminated in non-test builds).
pub fn setSlotVisionFreeTestHook(hook: ?*const fn (mlx.mlx_array) void) void {
    comptime std.debug.assert(build_options.test_seams);
    @import("test_seam_cells.zig").state().slot_vision_free_hook = if (hook) |f| @ptrCast(f) else null;
}

/// Inference thread only (the sole mlx caller), like every other free of a slot's arrays.
pub fn freeVisionArray(ve: mlx.mlx_array) void {
    if (comptime build_options.test_seams) {
        if (@import("test_seam_cells.zig").state().slot_vision_free_hook) |raw| {
            const hook: *const fn (mlx.mlx_array) void = @ptrCast(@alignCast(raw));
            hook(ve);
            return;
        }
    }
    _ = mlx.mlx_array_free(ve);
}

/// Opaque heap-allocated dynamic vision attach state owned inside `media.o` (`vision.VisionEncoder.Dynamic`).
pub const DynamicVisionOpaque = opaque {};

/// Resident or dynamic image tower of a served model (layout comptime-checked against `vision.VisionEncoder`).
pub const VisionEncoder = struct {
    pub const Mode = union(enum) {
        unloaded,
        resident: arch_media.Tower,
        dynamic: *DynamicVisionOpaque,
    };

    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    emb_cache: vision_emb_cache.VisionEmbCache = .{},
    mode: Mode = .unloaded,

    pub fn init(allocator: std.mem.Allocator, config: model_mod.ModelConfig, weights: *model_weights.Weights) anyerror!VisionEncoder {
        if (comptime split.call_media_extern) return media_call.visionEncoderInit(allocator, config, weights);
        return bitReinterpret(VisionEncoder, try localMedia().vision.VisionEncoder.init(allocator, config, weights));
    }

    pub fn initDynamic(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: model_mod.ModelConfig, attach_bytes: u64) anyerror!VisionEncoder {
        if (comptime split.call_media_extern) return media_call.visionInitDynamic(io, allocator, model_dir, config, attach_bytes);
        return bitReinterpret(VisionEncoder, try localMedia().vision.VisionEncoder.initDynamic(io, allocator, model_dir, config, attach_bytes));
    }

    pub fn deinit(self: *VisionEncoder) void {
        if (comptime split.call_media_extern) return media_call.visionEncoderDeinit(self);
        const impl: *localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        impl.deinit();
    }

    pub fn attach(self: *VisionEncoder) anyerror!void {
        if (comptime split.call_media_extern) return media_call.visionAttach(self);
        const impl: *localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.attachTower();
    }

    pub fn detach(self: *VisionEncoder) void {
        if (comptime split.call_media_extern) return media_call.visionDetach(self);
        const impl: *localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        impl.detachTower();
    }

    pub fn isDynamic(self: *const VisionEncoder) bool {
        if (comptime split.call_media_extern) return media_call.visionIsDynamic(self);
        const impl: *const localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.isDynamic();
    }

    pub fn isAttached(self: *const VisionEncoder) bool {
        if (comptime split.call_media_extern) return media_call.visionIsAttached(self);
        const impl: *const localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.isAttached();
    }

    pub fn attachBytes(self: *const VisionEncoder) u64 {
        if (comptime split.call_media_extern) return media_call.visionAttachBytes(self);
        const impl: *const localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.attachBytes();
    }

    pub fn setStaticLedger(self: *VisionEncoder, ledger_ptr: ?*@import("billing/ledger.zig").Ledger) void {
        if (comptime split.call_media_extern) return media_call.visionSetStaticLedger(self, ledger_ptr);
        const impl: *localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        impl.setStaticLedger(ledger_ptr);
    }

    pub fn forwardPatches(self: *VisionEncoder, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) anyerror!mlx.mlx_array {
        if (comptime split.call_media_extern) return media_call.visionEncoderForwardPatches(self, patches, grid_h, grid_w);
        const impl: *localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.forwardPatches(patches, grid_h, grid_w);
    }

    pub fn writesMedia(self: *const VisionEncoder) bool {
        if (comptime split.call_media_extern) return media_call.visionEncoderWritesMedia(self);
        const impl: *const localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.writesMedia();
    }

    pub fn forwardVideoPatches(self: *VisionEncoder, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) anyerror!mlx.mlx_array {
        if (comptime split.call_media_extern) return media_call.visionEncoderForwardVideoPatches(self, patches, grid_t, grid_h, grid_w);
        const impl: *localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.forwardVideoPatches(patches, grid_t, grid_h, grid_w);
    }

    pub fn supportsVideo(self: *const VisionEncoder) bool {
        if (comptime split.call_media_extern) return media_call.visionEncoderSupportsVideo(self);
        const impl: *const localMedia().vision.VisionEncoder = @ptrCast(@alignCast(self));
        return impl.supportsVideo();
    }
};

/// Narrow view of `LoadedModel` needed for vision encoding (keeps `vision_queue.zig` free of `model_registry.zig`).
pub const EncodeTarget = struct {
    config: ?*const model_mod.ModelConfig = null,
    handle: ?arch_handle.Handle = null,
    vision_encoder: ?*VisionEncoder = null,

    pub fn from(model: anytype) EncodeTarget {
        const T = @TypeOf(model);
        if (T == EncodeTarget) return model;
        if (T == *EncodeTarget or T == *const EncodeTarget) return model.*;
        return .{
            .config = model.config,
            .handle = model.handle,
            .vision_encoder = model.vision_encoder,
        };
    }
};

/// Narrow view of `Scheduler` needed for vision encoding (keeps `vision_queue.zig` free of `scheduler/*`).
pub const EncodeContext = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    vision: VisionHooks = .{},

    pub fn from(sch: anytype) EncodeContext {
        const T = @TypeOf(sch);
        if (T == EncodeContext) return sch;
        if (T == *EncodeContext or T == *const EncodeContext) return sch.*;
        return .{
            .allocator = sch.allocator,
            .io = sch.io,
            .vision = sch.services.vision,
        };
    }
};

/// Opaque handle to a heap-allocated `vision_queue.MediaEncode` owned inside `media.o`.
pub const MediaEncodeHandle = opaque {};

/// Cross-unit handle wrapper for deferred media encoding used by `SlotPrefillFor(MediaEncode)`.
pub const MediaEncode = struct {
    handle: ?*MediaEncodeHandle = null,

    /// Starts encoding and returns an initialized `MediaEncode` handle by value.
    /// Returning by value eliminates uninitialized-`self.end()` UB at the call site.
    pub fn begin(sch: anytype, model: anytype, d: *DeferredMedia, consumed_rows: usize, steps: EncodeSteps) anyerror!MediaEncode {
        const ctx = EncodeContext.from(sch);
        const target = EncodeTarget.from(model);
        const handle = if (comptime split.call_media_extern)
            try media_call.mediaEncodeBegin(ctx.allocator, ctx.io, ctx.vision, target, d, consumed_rows, steps)
        else
            try localMedia().vision_queue.createMediaEncode(ctx, target, d, consumed_rows, steps);
        return .{ .handle = handle };
    }

    pub fn stepsLeft(self: *const MediaEncode) u32 {
        const h = self.handle orelse return 0;
        if (comptime split.call_media_extern) return media_call.mediaEncodeStepsLeft(h);
        return localMedia().vision_queue.mediaEncodeStepsLeft(h);
    }

    pub fn step(self: *MediaEncode) EncodeStep {
        const h = self.handle orelse return .done;
        if (comptime split.call_media_extern) return media_call.mediaEncodeStep(h);
        return localMedia().vision_queue.mediaEncodeStep(h);
    }

    pub fn finish(self: *MediaEncode, refusal: *?MediaRefusal) anyerror!EncodedMedia {
        const h = self.handle orelse return .{ .embeddings = null, .skipped_rows = 0 };
        if (comptime split.call_media_extern) return media_call.mediaEncodeFinish(h, refusal);
        return localMedia().vision_queue.mediaEncodeFinish(h, refusal);
    }

    pub fn end(self: *MediaEncode) void {
        const h = self.handle orelse return;
        self.handle = null;
        if (comptime split.call_media_extern) {
            media_call.mediaEncodeEnd(h);
            return;
        }
        localMedia().vision_queue.destroyMediaEncode(h);
    }
};

// ── Cross-unit request_media dispatchers ────────────────────────────────────────────────────────

pub fn readContentParts(
    allocator: std.mem.Allocator,
    media: *RequestMedia,
    texts: *std.ArrayList([]const u8),
    parts: []const std.json.Value,
    vocab: WireVocab,
    pos: WirePos,
    vp: chat_mod.VisionPreproc,
) anyerror!ReadContent {
    if (comptime split.call_media_extern) return media_call.readContentParts(allocator, media, texts, parts, vocab, pos, vp);
    return localMedia().request_media.readContentParts(allocator, @ptrCast(@alignCast(media)), texts, parts, vocab, pos, vp);
}

pub fn readOpenAiMessages(wire: *WireMessages, items: []const std.json.Value, vp: chat_mod.VisionPreproc) anyerror!void {
    if (comptime split.call_media_extern) return media_call.readOpenAiMessages(wire, items, vp);
    return localMedia().request_media.readOpenAiMessages(@ptrCast(@alignCast(wire)), items, vp);
}

pub fn decodeImageUrlInto(allocator: std.mem.Allocator, list: *std.ArrayList(chat_mod.ImageData), url: []const u8, vp: chat_mod.VisionPreproc) ?[]const u8 {
    if (comptime split.call_media_extern) return media_call.decodeImageUrlInto(allocator, list, url, vp);
    return localMedia().request_media.decodeImageUrlInto(allocator, list, url, vp);
}

pub fn decodeEncodedImage(allocator: std.mem.Allocator, encoded: []const u8, config: *const model_mod.ModelConfig) ?chat_mod.ImageData {
    if (comptime split.call_media_extern) return media_call.decodeEncodedImage(allocator, encoded, config);
    return localMedia().request_media.decodeEncodedImage(allocator, encoded, config);
}

pub fn flattenMedia(allocator: std.mem.Allocator, messages: []const chat_mod.Message) anyerror!FlatMedia {
    if (comptime split.call_media_extern) return media_call.flattenMedia(allocator, messages);
    return localMedia().request_media.flattenMedia(allocator, messages);
}

pub fn placeRequestMedia(allocator: std.mem.Allocator, lm: anytype, messages: []const chat_mod.Message, flat: FlatMedia, ids: []const u32) anyerror!PlaceOutcome {
    const target = MediaTarget.from(lm);
    if (comptime split.call_media_extern) return media_call.placeRequestMedia(allocator, target, messages, flat, ids);
    return localMedia().request_media.placeRequestMediaTarget(allocator, target, messages, flat, ids);
}

pub fn prepareRequestMedia(
    allocator: std.mem.Allocator,
    lm: anytype,
    messages: []const chat_mod.Message,
    ids: *[]u32,
    ctx_limit: usize,
) anyerror!MediaOutcome {
    const target = MediaTarget.from(lm);
    if (comptime split.call_media_extern) return media_call.prepareRequestMedia(allocator, target, messages, ids, ctx_limit);
    return localMedia().request_media.prepareRequestMediaTarget(allocator, target, messages, ids, ctx_limit);
}

pub fn visionPreprocFromConfig(config: *const model_mod.ModelConfig) chat_mod.VisionPreproc {
    if (comptime split.call_media_extern) return media_call.visionPreprocFromConfig(config);
    return localMedia().request_media.visionPreprocFromConfig(config);
}

pub fn visionEncodeBill(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) EncodeBill {
    if (comptime split.call_media_extern) return media_call.visionEncodeBill(config, images, videos, rows);
    return localMedia().request_media.visionEncodeBill(config, images, videos, rows);
}

pub fn visionEncodeBillBytes(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) u64 {
    if (comptime split.call_media_extern) return media_call.visionEncodeBillBytes(config, images, videos, rows);
    return localMedia().request_media.visionEncodeBillBytes(config, images, videos, rows);
}

pub fn mediaInputs(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData) MediaInputs {
    if (comptime split.call_media_extern) return media_call.mediaInputs(config, images, videos);
    return localMedia().request_media.mediaInputs(config, images, videos);
}

pub fn towerFitFault(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize, available: u64) ?MediaFault {
    if (comptime split.call_media_extern) return media_call.towerFitFault(config, images, videos, rows, available);
    return localMedia().request_media.towerFitFault(config, images, videos, rows, available);
}

pub fn pastPlanRefusal(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData) ?MediaFault {
    if (comptime split.call_media_extern) return media_call.pastPlanRefusal(config, images);
    return localMedia().request_media.pastPlanRefusal(config, images);
}

pub const test_png_red = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEUlEQVR42mP4z8CAFTEMLQkAKP8/wc53yE8AAAAASUVORK5CYII=";
pub const test_png_blue = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEElEQVR42mNgYPiPAw0pCQCpcD/B/MtF/AAAAABJRU5ErkJggg==";

pub fn testOpenAiWire(body: []const u8) !struct { parsed: std.json.Parsed(std.json.Value), wire: WireMessages } {
    if (comptime !build_options.test_seams) @compileError("testOpenAiWire is test-only");
    const fx = @import("request_media_fixtures_test.zig");
    if (!@import("arch/media.zig").servesMode(fx.wire_vp.mode)) return error.SkipZigTest;
    const parsed = try @import("request_parse.zig").parseSpelled(std.testing.allocator, body);
    errdefer parsed.deinit();
    var wire = WireMessages.init(std.testing.allocator);
    errdefer wire.deinit();
    const root = if (parsed.value == .object) parsed.value.object else return error.InvalidMessages;
    const msgs = root.get("messages") orelse return error.InvalidMessages;
    if (msgs != .array) return error.InvalidMessages;
    try readOpenAiMessages(&wire, msgs.array.items, fx.wire_vp);
    return .{ .parsed = parsed, .wire = wire };
}
