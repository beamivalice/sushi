const std = @import("std");
const builtin = @import("builtin");
const test_note = @import("test_note.zig");
const fx = @import("request_media_fixtures_test.zig");
const tokenizer_mod = @import("text/tokenizer.zig");
const chat_mod = @import("chat.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const vision_common = @import("vision_common.zig");
const arch_media = @import("arch/media.zig");
const arch_registry = @import("arch/registry.zig");
const log = @import("log.zig");
const responses_mod = @import("responses.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const tokenize_cache_mod = @import("text/tokenize_cache.zig");
const vision_queue = @import("vision_queue.zig");
const model_load = @import("model_load.zig");
const model_registry_mod = @import("model_registry.zig");
const model_settings = @import("model_settings.zig");
const request_parse = @import("request_parse.zig");
const request_fields = @import("request_fields.zig");
const json_text = @import("text/json_text.zig");
const bills_refusal = @import("billing/refusal.zig");
const stb = @import("stb");
const webp = @import("webp");
const expectError = @import("test_expect.zig").expectError;
const Tokenizer = tokenizer_mod.Tokenizer;
const LoadedModel = model_registry_mod.LoadedModel;
const testing = std.testing;
const prefillHeadroomNow = @import("billing/root.zig").prefillHeadroomNow;

/// Where a request body keeps the message a media fault belongs to
/// (`messages[3]`, `input[1]`).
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

/// An Anthropic image block's source as a URL the decoder reads: base64 as a
/// data URL, a `url` source as given. Caller frees.
pub fn anthropicImageUrl(allocator: std.mem.Allocator, block: std.json.Value) !?[]u8 {
    const src = block.object.get("source") orelse return null;
    if (src != .object) return null;
    const stype = if (src.object.get("type")) |t| (if (t == .string) t.string else "") else "";
    if (std.mem.eql(u8, stype, "base64")) {
        const media_type = if (src.object.get("media_type")) |v| (if (v == .string) v.string else "image/png") else "image/png";
        const data = if (src.object.get("data")) |v| (if (v == .string) v.string else "") else "";
        if (data.len == 0) return null;
        return try std.fmt.allocPrint(allocator, "data:{s};base64,{s}", .{ media_type, data });
    }
    if (std.mem.eql(u8, stype, "url")) {
        const url = if (src.object.get("url")) |v| (if (v == .string) v.string else "") else "";
        if (url.len == 0) return null;
        return try allocator.dupe(u8, url);
    }
    return null;
}

/// Read a content array: text parts join as `joinedTextParts` does, and each
/// media part is decoded into `media` and placed at the text offset it sat at,
/// so the template renders its placeholder there.
pub fn readContentParts(
    allocator: std.mem.Allocator,
    media: *RequestMedia,
    texts: *std.ArrayList([]const u8),
    parts: []const std.json.Value,
    vocab: WireVocab,
    pos: WirePos,
    vp: chat_mod.VisionPreproc,
) !ReadContent {
    const img_slot = try media.openImages();
    const vid_slot = try media.openVideos();
    const aud_slot = try media.openAudio();
    var placed = std.ArrayList(chat_mod.MediaPart).empty;
    defer placed.deinit(allocator);
    // The length the joined text has reached: a media part renders there.
    var joined_len: usize = 0;
    for (parts) |part| {
        if (part != .object) continue;
        const tv = part.object.get("type") orelse continue;
        if (tv != .string) continue;
        const ptype = tv.string;
        if (std.mem.eql(u8, ptype, "text")) {
            const t = part.object.get("text") orelse continue;
            if (t != .string or t.string.len == 0) continue;
            joined_len += t.string.len + @intFromBool(joined_len > 0);
        } else if (vocab == .openai and std.mem.eql(u8, ptype, "image_url")) {
            switch (openAiImageDetail(part)) {
                .ok => |detail| {
                    if (media.addImageWithDetail(img_slot, openAiImageUrl(part), detail, vp, pos))
                        try placed.append(allocator, .{ .at = joined_len, .kind = .image });
                },
                .invalid => |reason| {
                    media.n_images += 1;
                    if (media.n_images <= chat_mod.MAX_REQUEST_IMAGES and media.fault == null) {
                        media.fault = MediaFault.init(false, "{s}[{d}]: {s}", .{ pos.list, pos.index, reason });
                    }
                },
            }
        } else if (vocab == .anthropic and std.mem.eql(u8, ptype, "image")) {
            const url = try anthropicImageUrl(allocator, part);
            defer if (url) |u| allocator.free(u);
            if (media.addImage(img_slot, url, vp, pos))
                try placed.append(allocator, .{ .at = joined_len, .kind = .image });
        } else if (vocab == .openai and std.mem.eql(u8, ptype, "video_url")) {
            // A video is either an ordered array of frame image data URLs (`frames: [...]`)
            // or an inline base64 container data URL (`url: "data:video/mp4|quicktime|x-matroska;base64,..."`).
            var frame_urls = std.ArrayList([]const u8).empty;
            defer frame_urls.deinit(allocator);
            var video_data_url: ?[]const u8 = null;
            var fps: f64 = 24;
            var explicit_fps: ?f64 = null;
            if (part.object.get("video_url")) |vid_val| switch (vid_val) {
                .string => |s| video_data_url = s,
                .object => |vid_obj| {
                    if (vid_obj.get("fps")) |v| {
                        const rate: f64 = request_parse.jsonNumber(v) orelse 0;
                        if (std.math.isFinite(rate) and rate > 0) {
                            fps = rate;
                            explicit_fps = rate;
                        }
                    }
                    if (vid_obj.get("frames")) |frames| if (frames == .array) {
                        // Cap collection at MAX_VIDEO_FRAMES + 1 so an attacker sending
                        // thousands of frames is refused before building a huge slice.
                        for (frames.array.items) |f| if (f == .string) {
                            try frame_urls.append(allocator, f.string);
                            if (frame_urls.items.len > MAX_VIDEO_FRAMES) break;
                        };
                    };
                    if (frame_urls.items.len == 0) {
                        if (vid_obj.get("url")) |u| if (u == .string) {
                            video_data_url = u.string;
                        };
                    }
                },
                else => {},
            };
            const added = if (video_data_url) |u|
                media.addVideoUrl(vid_slot, u, explicit_fps, vp, pos)
            else
                media.addVideo(vid_slot, frame_urls.items, vp, pos);
            if (added) {
                const videos = media.videos(vid_slot);
                if (video_data_url == null or explicit_fps != null) {
                    videos.items[videos.items.len - 1].fps = fps;
                }
                try placed.append(allocator, .{ .at = joined_len, .kind = .video });
            }
        } else if (vocab == .openai and std.mem.eql(u8, ptype, "input_audio")) {
            const data: ?[]const u8 = if (part.object.get("input_audio")) |a| (if (a == .object) (if (a.object.get("data")) |d| (if (d == .string) d.string else null) else null) else null) else null;
            media.addAudio(aud_slot, data, pos);
        }
    }
    const joined = try request_parse.joinedTextParts(allocator, parts);
    if (joined.owned) texts.append(allocator, joined.text) catch |err| {
        allocator.free(joined.text);
        return err;
    };
    return .{
        .text = joined.text,
        .images = media.imagesSlice(img_slot),
        .videos = media.videosSlice(vid_slot),
        .audio = media.audioSlice(aud_slot),
        .media_parts = try media.ownParts(&placed),
    };
}

/// A request body's messages and every buffer they borrow, owned in one place.
pub const WireMessages = struct {
    allocator: std.mem.Allocator,
    messages: std.ArrayList(chat_mod.Message) = .empty,
    media: RequestMedia,
    tool_call_lists: std.ArrayList([]const chat_mod.ToolCall) = .empty,
    /// Joined text, serialized tool arguments and other strings messages borrow.
    texts: std.ArrayList([]const u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) WireMessages {
        return .{ .allocator = allocator, .media = RequestMedia.init(allocator) };
    }

    /// The one way a reader adds a message: one that carries nothing is dropped (`Message.carriesNothing`).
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

/// Every message of a chat-completions body, each with its media decoded and
/// placed where it sat — user, tool or any other role.
pub fn readOpenAiMessages(wire: *WireMessages, items: []const std.json.Value, vp: chat_mod.VisionPreproc) !void {
    const allocator = wire.allocator;
    for (items, 0..) |msg_val, raw_index| {
        const message = try request_fields.messageOf(msg_val);
        const obj = message.obj;
        const role = chat_mod.canonicalRole(message.role);

        var read: ReadContent = .{};
        switch (try request_fields.contentOf(obj.get("content"))) {
            .none => {},
            .text => |t| read.text = t,
            .parts => |parts| read = try readContentParts(allocator, &wire.media, &wire.texts, parts, .openai, .{ .list = "messages", .index = raw_index }, vp),
        }

        var msg_tool_calls: ?[]const chat_mod.ToolCall = null;
        if (std.mem.eql(u8, role, "assistant")) {
            if (obj.get("tool_calls")) |tc_val| {
                if (tc_val == .array) {
                    var tcs = std.ArrayList(chat_mod.ToolCall).empty;
                    defer tcs.deinit(allocator);
                    for (tc_val.array.items) |tc_item| {
                        if (tc_item != .object) continue;
                        const tc_id = if (tc_item.object.get("id")) |v| (if (v == .string) v.string else "") else "";
                        const func = tc_item.object.get("function") orelse continue;
                        if (func != .object) continue;
                        const fn_name = if (func.object.get("name")) |v| (if (v == .string) v.string else "") else "";
                        const args = try json_text.callArguments(allocator, func.object.get("arguments"));
                        if (args.owned) wire.texts.append(allocator, args.text) catch |e| {
                            allocator.free(args.text);
                            return e;
                        };
                        try tcs.append(allocator, .{ .id = tc_id, .name = fn_name, .arguments = args.text });
                    }
                    if (tcs.items.len > 0) {
                        const owned = try tcs.toOwnedSlice(allocator);
                        wire.tool_call_lists.append(allocator, owned) catch |e| {
                            allocator.free(owned);
                            return e;
                        };
                        msg_tool_calls = owned;
                    }
                }
            }
        }

        const tool_call_id: ?[]const u8 = if (std.mem.eql(u8, role, "tool"))
            (if (obj.get("tool_call_id")) |v| (if (v == .string) v.string else null) else null)
        else
            null;

        // Reasoning the client round-trips on assistant history. Dropping it
        // starves templates that persist reasoning across turns: every
        // prior turn renders the empty <think></think> nothink signature and
        // the model stops thinking from turn 2 of a session.
        const msg_reasoning: ?[]const u8 = if (std.mem.eql(u8, role, "assistant"))
            request_parse.messageReasoningFromObj(obj)
        else
            null;

        // DeepSeek-V4.1's quick instruction; `request_fields` refused any name outside the six.
        const msg_task: ?[]const u8 = if (obj.get("task")) |v| (if (v == .string) v.string else null) else null;

        try wire.push(.{
            .role = role,
            .content = read.text,
            .tool_calls = msg_tool_calls,
            .tool_call_id = tool_call_id,
            .images = read.images,
            .videos = read.videos,
            .audio = read.audio,
            .media_parts = read.media_parts,
            .reasoning_content = msg_reasoning,
            .task = msg_task,
        });
    }
}

/// The encode's fit check, before it runs: `visionEncodeBill` must fit what the
/// GPU has left.
pub fn towerFitFault(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize, available: u64) ?MediaFault {
    if (config.qv_heads == 0) return null;
    const bill = visionEncodeBill(config, images, videos, rows);
    const worst = bill.largest_group_patches;
    const needed = bill.bytes;
    if (needed <= available) return null;
    const u = bills_refusal.Mem.unitOf(needed, available);
    return MediaFault.init(false, "This image or video needs {f} of GPU memory to encode, and {f} is available (its largest block is {d} patches).\nTo send it:\n- Send a smaller image or a shorter video, or fewer at once.\n- Quit other apps or unload another model on the Models page, then retry.", .{ bills_refusal.Mem.need(needed, u), bills_refusal.Mem.have(available, u), worst });
}

// 8x8 solid PNGs: red and blue.
pub const test_png_red = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEUlEQVR42mP4z8CAFTEMLQkAKP8/wc53yE8AAAAASUVORK5CYII=";
pub const test_png_blue = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEElEQVR42mNgYPiPAw0pCQCpcD/B/MtF/AAAAABJRU5ErkJggg==";

pub fn testOpenAiWire(body: []const u8) !struct { parsed: std.json.Parsed(std.json.Value), wire: WireMessages } {
    // The processor is the arch's: a build without it cannot decode these images.
    if (!arch_media.servesMode(fx.wire_vp.mode)) return error.SkipZigTest;
    const parsed = try request_parse.parseSpelled(std.testing.allocator, body);
    errdefer parsed.deinit();
    var wire = WireMessages.init(std.testing.allocator);
    errdefer wire.deinit();
    const root = if (parsed.value == .object) parsed.value.object else return error.InvalidMessages;
    const msgs = root.get("messages") orelse return error.InvalidMessages;
    if (msgs != .array) return error.InvalidMessages;
    try readOpenAiMessages(&wire, msgs.array.items, fx.wire_vp);
    return .{ .parsed = parsed, .wire = wire };
}

const Processors = struct { qwen: ?chat_mod.VisionPreproc, mimo: ?chat_mod.VisionPreproc, glm5: ?chat_mod.VisionPreproc, dsv41: ?chat_mod.VisionPreproc, step5: ?chat_mod.VisionPreproc };

fn processors() Processors {
    const cfgs = fx.towerConfigs();
    return .{
        .qwen = if (cfgs[0]) |*c| visionPreprocFromConfig(c) else null,
        .mimo = if (cfgs[1]) |*c| visionPreprocFromConfig(c) else null,
        .glm5 = if (cfgs[2]) |*c| visionPreprocFromConfig(c) else null,
        .dsv41 = testVp("deepseek_v41"),
        .step5 = testVp("step5_vl"),
    };
}

const test_png_0 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACgAAAAeCAIAAADRv8uKAAAI1UlEQVR42g3Noc6CUACAUZIjGJiJ5AgGZiI5goGZbnIEA/sSyREMzERyBAMzkRzBwEw3OYKBmW5yBAMzkRzBwHyK/z8vcDRNY6Qx1phomBpTjZnGXMPRWGgsNVYaQmOtsdFAI9TYauw09hqJxkHjqHHSyDXOGheNq4bUuGncNR4aSuOp8dJ4a3QaH42vxk9D03RGOmOdiY6pM9WZ6cx1HJ2FzlJnpSN01jobHXRCna3OTmevk+gcdI46J51c56xz0bnqSJ2bzl3noaN0njovnbdOp/PR+er89P/YYGQwNpgYmAZTg5nB3MAxWBgsDVYGwmBtsDHAIDTYGuwM9gaJwcHgaHAyyA3OBheDq4E0uBncDR4GyuBp8DJ4G3QGH4Ovwc/4j01GJmOTiYlpMjWZmcxNHJOFydJkZSJM1iYbE0xCk63JzmRvkpgcTI4mJ5Pc5GxyMbmaSJObyd3kYaJMniYvk7dJZ/Ix+Zr8zP/YYmQxtphYmBZTi5nF3MKxWFgsLVYWwmJtsbHAIrTYWuws9haJxcHiaHGyyC3OFheLq4W0uFncLR4WyuJp8bJ4W3QWH4uvxc/6j21GNmObiY1pM7WZ2cxtHJuFzdJmZSNs1jYbG2xCm63NzmZvk9gcbI42J5vc5mxzsbnaSJubzd3mYaNsnjYvm7dNZ/Ox+dr87P/YYeQwdpg4mA5Th5nD3MFxWDgsHVYOwmHtsHHAIXTYOuwc9g6Jw8Hh6HByyB3ODheHq4N0uDncHR4OyuHp8HJ4O3QOH4evw8/5j11GLmOXiYvpMnWZucxdHJeFy9Jl5SJc1i4bF1xCl63LzmXvkrgcXI4uJ5fc5exycbm6SJeby93l4aJcni4vl7dL5/Jx+br83P/YY+Qx9ph4mB5Tj5nH3MPxWHgsPVYewmPtsfHAI/TYeuw89h6Jx8Hj6HHyyD3OHhePq4f0uHncPR4eyuPp8fJ4e3QeH4+vx8/7jwUjwVgwEZiCqWAmmAscwUKwFKwEQrAWbAQIQsFWsBPsBYngIDgKToJccBZcBFeBFNwEd8FDoARPwUvwFnSCj+Ar+In/2GfkM/aZ+Jg+U5+Zz9zH8Vn4LH1WPsJn7bPxwSf02frsfPY+ic/B5+hz8sl9zj4Xn6uP9Ln53H0ePsrn6fPyeft0Ph+fr8/P/48DRgHjgEmAGTANmAXMA5yARcAyYBUgAtYBmwACwoBtwC5gH5AEHAKOAaeAPOAccAm4BsiAW8A94BGgAp4Br4B3QBfwCfgG/IL/OGQUMg6ZhJgh05BZyDzECVmELENWISJkHbIJISQM2YbsQvYhScgh5BhyCslDziGXkGuIDLmF3EMeISrkGfIKeYd0IZ+Qb8gv/I8jRhHjiEmEGTGNmEXMI5yIRcQyYhUhItYRmwgiwohtxC5iH5FEHCKOEaeIPOIccYm4RsiIW8Q94hGhIp4Rr4h3RBfxifhG/KL/OGYUM46ZxJgx05hZzDzGiVnELGNWMSJmHbOJISaM2cbsYvYxScwh5hhzisljzjGXmGuMjLnF3GMeMSrmGfOKecd0MZ+Yb8wv/o8TRgnjhEmCmTBNmCXME5yERcIyYZUgEtYJmwQSwoRtwi5hn5AkHBKOCaeEPOGccEm4JsiEW8I94ZGgEp4Jr4R3QpfwSfgm/JL/OGWUMk6ZpJgp05RZyjzFSVmkLFNWKSJlnbJJISVM2absUvYpScoh5ZhySslTzimXlGuKTLml3FMeKSrlmfJKead0KZ+Ub8ov/Y8zRhnjjEmGmTHNmGXMM5yMRcYyY5UhMtYZmwwywoxtxi5jn5FkHDKOGaeMPOOcccm4ZsiMW8Y945GhMp4Zr4x3Rpfxyfhm/LL/OGeUM86Z5Jg505xZzjzHyVnkLHNWOSJnnbPJISfM2ebscvY5Sc4h55hzyslzzjmXnGuOzLnl3HMeOSrnmfPKeed0OZ+cb84v/48LRgXjgkmBWTAtmBXMC5yCRcGyYFUgCtYFmwIKwoJtwa5gX5AUHAqOBaeCvOBccCm4FsiCW8G94FGgCp4Fr4J3QVfwKfgW/Ir/uGRUMi6ZlJgl05JZybzEKVmULEtWJaJkXbIpoSQs2ZbsSvYlScmh5FhyKslLziWXkmuJLLmV3EseJarkWfIqeZd0JZ+Sb8mv/I8lI8lYMpGYkqlkJplLHMlCspSsJEKylmwkSELJVrKT7CWJ5CA5Sk6SXHKWXCRXiZTcJHfJQ6IkT8lL8pZ0ko/kK/nJ/7hiVDGumFSYFdOKWcW8wqlYVCwrVhWiYl2xqaAirNhW7Cr2FUnFoeJYcarIK84Vl4prhay4VdwrHhWq4lnxqnhXdBWfim/Fr/qPa0Y145pJjVkzrZnVzGucmkXNsmZVI2rWNZsaasKabc2uZl+T1BxqjjWnmrzmXHOpudbImlvNveZRo2qeNa+ad01X86n51vzq/1gxUowVE4WpmCpmirnCUSwUS8VKIRRrxUaBIlRsFTvFXpEoDoqj4qTIFWfFRXFVSMVNcVc8FErxVLwUb0Wn+Ci+ip/6jxtGDeOGSYPZMG2YNcwbnIZFw7Jh1SAa1g2bBhrChm3DrmHfkDQcGo4Np4a84dxwabg2yIZbw73h0aAang2vhndD1/Bp+Db8mv+4ZdQybpm0mC3TllnLvMVpWbQsW1YtomXdsmmhJWzZtuxa9i1Jy6Hl2HJqyVvOLZeWa4tsubXcWx4tquXZ8mp5t3Qtn5Zvy6/9jztGHeOOSYfZMe2Ydcw7nI5Fx7Jj1SE61h2bDjrCjm3HrmPfkXQcOo4dp46849xx6bh2yI5bx73j0aE6nh2vjndH1/Hp+Hb8uv+4Z9Qz7pn0mD3TnlnPvMfpWfQse1Y9omfds+mhJ+zZ9ux69j1Jz6Hn2HPqyXvOPZeea4/sufXcex49qufZ8+p593Q9n55vz6//jwdGA+OByYA5MB2YDcwHnIHFwHJgNSAG1gObAQbCge3AbmA/kAwcBo4Dp4F84DxwGbgOyIHbwH3gMaAGngOvgfdAN/AZ+A78Bv4AX5HqXFlF7pYAAAAASUVORK5CYII=";
const test_png_1 = "data:image/png;base64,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";
const test_png_2 = "data:image/png;base64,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";

/// A grayscale PNG of `w` x `h` as a data URL: stored deflate blocks, so any size builds without an encoder.
fn testPngUrl(a: std.mem.Allocator, w: u32, h: u32) ![]u8 {
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(a);
    for (0..h) |y| {
        try raw.append(a, 0);
        for (0..w) |x| try raw.append(a, @truncate(x *% 7 +% y *% 13));
    }
    var z = std.ArrayList(u8).empty;
    defer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    var off: usize = 0;
    while (true) {
        const n = @min(raw.items.len - off, 65535);
        const last = off + n == raw.items.len;
        try z.append(a, @intFromBool(last));
        var len: [4]u8 = undefined;
        std.mem.writeInt(u16, len[0..2], @intCast(n), .little);
        std.mem.writeInt(u16, len[2..4], @intCast(~@as(u16, @intCast(n))), .little);
        try z.appendSlice(a, &len);
        try z.appendSlice(a, raw.items[off..][0..n]);
        off += n;
        if (last) break;
    }
    var adler: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler, std.hash.Adler32.hash(raw.items), .big);
    try z.appendSlice(a, &adler);

    var png = std.ArrayList(u8).empty;
    defer png.deinit(a);
    try png.appendSlice(a, &.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a });
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    @memcpy(ihdr[8..13], &[_]u8{ 8, 0, 0, 0, 0 });
    for ([_]struct { []const u8, []const u8 }{ .{ "IHDR", &ihdr }, .{ "IDAT", z.items }, .{ "IEND", "" } }) |chunk| {
        var word: [4]u8 = undefined;
        std.mem.writeInt(u32, &word, @intCast(chunk[1].len), .big);
        try png.appendSlice(a, &word);
        const body_at = png.items.len;
        try png.appendSlice(a, chunk[0]);
        try png.appendSlice(a, chunk[1]);
        std.mem.writeInt(u32, &word, std.hash.Crc32.hash(png.items[body_at..]), .big);
        try png.appendSlice(a, &word);
    }
    const prefix = "data:image/png;base64,";
    const out = try a.alloc(u8, prefix.len + std.base64.standard.Encoder.calcSize(png.items.len));
    @memcpy(out[0..prefix.len], prefix);
    _ = std.base64.standard.Encoder.encode(out[prefix.len..], png.items);
    return out;
}

/// The processor of the enabled arch serving `model_type`; a test of an arch the build left out passes unrun.
pub fn testVp(model_type: []const u8) ?chat_mod.VisionPreproc {
    const cfg = arch_media.testConfig(model_type) orelse return null;
    return visionPreprocFromConfig(&cfg);
}

test "a request holds its images as the files it was sent, not the patches they decode to" {
    const a = std.testing.allocator;
    const vp = testVp("deepseek_v41") orelse return;
    const urls = [_][]const u8{ test_png_0, test_png_1, test_png_2 };
    var media = RequestMedia.init(a);
    defer media.deinit();
    const list = media.images(try media.openImages());
    var file_bytes: u64 = 0;
    var decoded_bytes: u64 = 0;
    const feat: u64 = 3 * @as(u64, vp.patch) * vp.patch * 4;
    for (0..300) |i| {
        const url = urls[i % urls.len];
        try std.testing.expect(appendImageUrlContent(a, list, url, vp));
        const img = list.items[list.items.len - 1];
        try std.testing.expect(img.undecoded);
        file_bytes += std.base64.standard.Decoder.calcSizeForSlice(url[std.mem.indexOf(u8, url, ";base64,").? + 8 ..]) catch unreachable;
        decoded_bytes += @as(u64, img.grid_h) * img.grid_w * feat;
    }
    var held: u64 = 0;
    for (list.items) |img| held += img.pixels.len;
    try std.testing.expectEqual(file_bytes, held);
    // Every one of these upscales to the processor's minimum canvas, so a decode is thousands of times the file.
    try std.testing.expect(held * 100 < decoded_bytes);
}

test "the plan read from an image's header is the grid and size its full decode reaches" {
    const a = std.testing.allocator;
    const sizes = [_][2]u32{
        .{ 1, 1 },     .{ 7, 5 },       .{ 32, 32 },   .{ 40, 30 },    .{ 100, 3 },
        .{ 3, 100 },   .{ 640, 480 },   .{ 480, 640 }, .{ 1280, 720 }, .{ 3000, 20 },
        .{ 20, 3000 }, .{ 1920, 1080 },
    };
    var modes = std.ArrayList(chat_mod.VisionPreproc).empty;
    defer modes.deinit(a);
    if (testVp("deepseek_v41")) |vp| try modes.append(a, vp);
    if (testVp("step5_vl")) |vp| try modes.append(a, vp);
    for (fx.vision_modes) |vp| if (arch_media.servesMode(vp.mode)) try modes.append(a, vp);
    const dsv_config = arch_media.testConfig("deepseek_v41");

    const Ctx = struct {
        a: std.mem.Allocator,
        sizes: []const [2]u32,
        modes: []const chat_mod.VisionPreproc,
        dsv_config: @TypeOf(dsv_config),
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            for (ctx.sizes) |size| {
                const big = @as(u64, size[0]) * @as(u64, size[1]) >= 640 * 480;
                const alloc = if (big) arena.allocator() else ctx.a;
                const url = testPngUrl(alloc, size[0], size[1]) catch |e| {
                    ctx.err = e;
                    return;
                };
                defer if (!big) alloc.free(url);
                const b64 = url[std.mem.indexOf(u8, url, ";base64,").? + 8 ..];
                for (ctx.modes) |vp| {
                    const eager = parseImageUrlContent(alloc, url, vp);
                    const lazy = planEncodedImage(alloc, b64, vp);
                    defer if (!big) {
                        if (lazy) |img| alloc.free(img.pixels);
                    };
                    defer if (!big) {
                        if (eager) |img| alloc.free(img.pixels);
                    };
                    std.testing.expectEqual(eager == null, lazy == null) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    const want = eager orelse continue;
                    const got = lazy.?;
                    std.testing.expect(got.undecoded) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    std.testing.expectEqual(want.width, got.width) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    std.testing.expectEqual(want.height, got.height) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    std.testing.expectEqual(want.grid_h, got.grid_h) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    std.testing.expectEqual(want.grid_w, got.grid_w) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    // The rows the prompt places for the plan are the rows the tower will produce.
                    if (arch_media.modeNamed("dsv41") == vp.mode) {
                        std.testing.expectEqual(
                            arch_media.imageRows(&ctx.dsv_config.?, vp.merge, want.grid_h, want.grid_w),
                            arch_media.imageRows(&ctx.dsv_config.?, vp.merge, got.grid_h, got.grid_w),
                        ) catch |e| {
                            ctx.err = e;
                            return;
                        };
                    }
                }
                if (big) _ = arena.reset(.retain_capacity);
            }
        }
    };

    var ctxs: [8]Ctx = undefined;
    const n_active = @min(sizes.len, 8);
    var spawned: usize = 0;
    var threads: [7]std.Thread = undefined;
    var i: usize = 0;
    while (i < n_active) : (i += 1) {
        const start = (sizes.len * i) / n_active;
        const end = (sizes.len * (i + 1)) / n_active;
        ctxs[i] = .{
            .a = a,
            .sizes = sizes[start..end],
            .modes = modes.items,
            .dsv_config = dsv_config,
        };
        if (i < n_active - 1) {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
                Ctx.run(&ctxs[i]);
                continue;
            };
            spawned += 1;
        }
    }
    Ctx.run(&ctxs[n_active - 1]);
    for (threads[0..spawned]) |t| t.join();
    for (ctxs[0..n_active]) |c| if (c.err) |e| return e;
}

test "decoding a held image later gives the patches an up-front decode gave" {
    const a = std.testing.allocator;
    var modes = std.ArrayList(chat_mod.VisionPreproc).empty;
    defer modes.deinit(a);
    if (testVp("deepseek_v41")) |vp| try modes.append(a, vp);
    if (testVp("step5_vl")) |vp| try modes.append(a, vp);
    for (fx.vision_modes) |vp| if (arch_media.servesMode(vp.mode)) try modes.append(a, vp);
    for ([_][]const u8{ test_png_0, test_png_1, test_png_2 }) |url| {
        for (modes.items) |mode| {
            const eager = parseImageUrlContent(a, url, mode) orelse return error.DecodeFailed;
            defer a.free(eager.pixels);
            const held = imageUrlContent(a, url, mode) orelse return error.DecodeFailed;
            defer a.free(held.pixels);
            try std.testing.expect(held.undecoded);
            const later = decodeImageToPixels(a, held.pixels, mode) orelse return error.DecodeFailed;
            defer a.free(later.pixels);
            try std.testing.expectEqualSlices(u8, eager.pixels, later.pixels);
            try std.testing.expectEqual(eager.grid_h, later.grid_h);
            try std.testing.expectEqual(eager.grid_w, later.grid_w);
        }
    }
}

test "the encode bill of a held image is the bill of its decode" {
    const a = std.testing.allocator;
    const cfg = arch_media.testConfig("deepseek_v41") orelse return;
    const vp = visionPreprocFromConfig(&cfg);
    for ([_][]const u8{ test_png_0, test_png_1, test_png_2 }) |url| {
        const eager = parseImageUrlContent(a, url, vp) orelse return error.DecodeFailed;
        defer a.free(eager.pixels);
        const held = imageUrlContent(a, url, vp) orelse return error.DecodeFailed;
        defer a.free(held.pixels);
        const rows = arch_media.imageRows(&cfg, vp.merge, eager.grid_h, eager.grid_w);
        const want = visionEncodeBill(&cfg, &.{eager}, &.{}, rows);
        const got = visionEncodeBill(&cfg, &.{held}, &.{}, rows);
        try std.testing.expectEqual(want.bytes, got.bytes);
        try std.testing.expectEqual(want.largest_group_patches, got.largest_group_patches);
    }
}

test "an image the header cannot place is refused when the request is read" {
    const a = std.testing.allocator;
    const vp = testVp("deepseek_v41") orelse return;
    var media = RequestMedia.init(a);
    defer media.deinit();
    const list = media.images(try media.openImages());
    try std.testing.expect(!appendImageUrlContent(a, list, "data:image/png;base64,AAAA", vp));
    try std.testing.expect(!appendImageUrlContent(a, list, "data:image/png;base64,!!!!", vp));
    try std.testing.expectEqual(@as(usize, 0), list.items.len);
}

test "an undecoded image's chain key is the key its decoded pixels always had" {
    const a = std.testing.allocator;
    const dsv = arch_media.testConfig("deepseek_v41");
    const qwen: model_mod.ModelConfig = .{ .qwen_vision = true, .qv_patch = 16, .qv_temporal_patch = 2, .qv_merge = 2, .qv_min_pixels = 65536, .qv_max_pixels = 1048576 };
    const urls = [_][]const u8{ test_png_0, test_png_1, test_png_2 };
    for ([_]?model_mod.ModelConfig{ dsv, qwen }) |maybe| {
        if (maybe == null or !arch_media.claimed(&maybe.?)) continue;
        const config = &maybe.?;
        const vp = visionPreprocFromConfig(config);
        // More images than one decode window, so the key crosses a refill.
        const n = 2 * vision_queue.decode_workers + 3;
        var eager: [n]chat_mod.ImageData = undefined;
        var held: [n]chat_mod.ImageData = undefined;
        var placed: [n]PlacedMedia = undefined;
        for (0..n) |i| {
            eager[i] = parseImageUrlContent(a, urls[i % urls.len], vp) orelse return error.DecodeFailed;
            held[i] = imageUrlContent(a, urls[i % urls.len], vp) orelse return error.DecodeFailed;
            try std.testing.expect(held[i].undecoded);
            placed[i] = .{ .kind = .image, .start = 3 + 10 * i, .rows = 1, .token_len = 1 };
        }
        defer for (0..n) |i| {
            a.free(eager[i].pixels);
            a.free(held[i].pixels);
        };
        // `mediaChain` over decoded pixels is main's key code, unchanged.
        const want = try mediaChain(a, &placed, &eager, &.{}, null);
        defer a.free(want);
        var bad: usize = 0;
        const got = try keyMedia(a, config, &placed, &held, &.{}, &bad);
        defer a.free(got);
        try std.testing.expectEqualSlices(prefix_cache_mod.MediaSpan, want, got);
    }
}

test "the chain key of a decoded image is pinned and content-addressed (start-invariant)" {
    const a = std.testing.allocator;
    const vp = testVp("deepseek_v41") orelse return;
    const img = parseImageUrlContent(a, test_png_0, vp) orelse return error.DecodeFailed;
    defer a.free(img.pixels);
    const img2 = parseImageUrlContent(a, test_png_1, vp) orelse return error.DecodeFailed;
    defer a.free(img2.pixels);

    const chain = try mediaChain(a, &.{.{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }}, &.{img}, &.{}, null);
    defer a.free(chain);
    try std.testing.expectEqual(@as(usize, 3), chain[0].start);
    try std.testing.expectEqual(@as(usize, 1), chain[0].len);
    try std.testing.expectEqual(@as(u64, 16399211001707593167), chain[0].key);

    // Moving `start` preserves the exact content-addressed key while updating `span.start`.
    const moved = try mediaChain(a, &.{.{ .kind = .image, .start = 99, .rows = 1, .token_len = 1 }}, &.{img}, &.{}, null);
    defer a.free(moved);
    try std.testing.expectEqual(@as(usize, 99), moved[0].start);
    try std.testing.expectEqual(@as(usize, 1), moved[0].len);
    try std.testing.expectEqual(chain[0].key, moved[0].key);

    // Changing `rows`, `token_len`, or decoded pixels produces a distinct key.
    const diff_rows = try mediaChain(a, &.{.{ .kind = .image, .start = 3, .rows = 2, .token_len = 1 }}, &.{img}, &.{}, null);
    defer a.free(diff_rows);
    try std.testing.expect(diff_rows[0].key != chain[0].key);

    const diff_len = try mediaChain(a, &.{.{ .kind = .image, .start = 3, .rows = 1, .token_len = 3 }}, &.{img}, &.{}, null);
    defer a.free(diff_len);
    try std.testing.expectEqual(@as(usize, 3), diff_len[0].len);
    try std.testing.expect(diff_len[0].key != chain[0].key);

    const diff_px = try mediaChain(a, &.{.{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }}, &.{img2}, &.{}, null);
    defer a.free(diff_px);
    try std.testing.expect(diff_px[0].key != chain[0].key);
}

test "a request whose image will not decode is refused naming it when it is keyed" {
    const a = std.testing.allocator;
    const cfg = arch_media.testConfig("deepseek_v41") orelse return;
    const vp = visionPreprocFromConfig(&cfg);
    const good = imageUrlContent(a, test_png_0, vp) orelse return error.DecodeFailed;
    defer a.free(good.pixels);
    var bad_file = good;
    bad_file.pixels = "not an image";
    const images = [_]chat_mod.ImageData{ good, bad_file };
    const placed = [_]PlacedMedia{ .{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }, .{ .kind = .image, .start = 9, .rows = 1, .token_len = 1 } };
    var bad: usize = 0;
    try expectError(error.ImageUndecodable, keyMedia(a, &cfg, &placed, &images, &.{}, &bad));
    try std.testing.expectEqual(@as(usize, 1), bad);
}

/// A request carrying images/video/audio on a model serving WITHOUT its tower
/// (`--no-vision`, or a checkpoint with no vision weights) is refused by name.
/// Before this the media parts were parsed and then silently dropped — the
/// model answered the text alone (a 200 with a hallucinated "Sky" for a house).
/// A streamed load left its tower off only because nothing asked for it (not `--no-vision`).
fn streamedTowerOffByDefault(config: *const model_mod.ModelConfig) bool {
    const choice = model_load.visionChoiceFor(config, true);
    return config.expert_streaming and config.has_vision and !choice.on and choice.source == .default;
}

fn mediaRejectReason(messages: []const chat_mod.Message, streamed_tower_off: bool) ?[]const u8 {
    for (messages) |m| {
        if (m.images != null or m.videos != null) return if (streamed_tower_off)
            "This model streams its experts from SSD and was loaded without its vision tower; relaunch with --vision to accept image/video content"
        else
            "This model is serving without its vision tower (--no-vision or no vision weights); image/video content is not supported";
        if (m.audio != null) return "This model is serving without its audio embedder; input_audio content is not supported";
    }
    return null;
}

test "mediaRejectReason: media on a tower-less model is refused by name, text passes" {
    const t = std.testing;
    const text = [_]chat_mod.Message{.{ .role = "user", .content = "hi" }};
    try t.expect(mediaRejectReason(&text, false) == null);
    const img = [_]chat_mod.Message{ .{ .role = "user", .content = "hi" }, .{ .role = "user", .content = "look", .images = &[_]chat_mod.ImageData{} } };
    try t.expect(std.mem.indexOf(u8, mediaRejectReason(&img, false).?, "vision tower") != null);
    const aud = [_]chat_mod.Message{.{ .role = "user", .content = "listen", .audio = &[_]chat_mod.AudioData{} }};
    try t.expect(std.mem.indexOf(u8, mediaRejectReason(&aud, false).?, "audio") != null);
    // A streamed load that left its tower off names the flag that loads it.
    const streamed = mediaRejectReason(&img, true).?;
    try t.expect(std.mem.indexOf(u8, streamed, "streams its experts") != null);
    try t.expect(std.mem.indexOf(u8, streamed, "--vision") != null);
    try t.expect(std.mem.indexOf(u8, streamed, "--no-vision") == null);
}

test "only a streamed load whose tower is off by default names --vision in its media refusal" {
    try test_note.needArchs(&.{"dsv41"});
    const t = std.testing;
    const saved = model_settings.vision_flag;
    defer model_settings.vision_flag = saved;
    var cfg = model_mod.ModelConfig{ .has_vision = true, .expert_streaming = true };
    model_settings.vision_flag = null;
    try t.expect(streamedTowerOffByDefault(&cfg));
    model_settings.vision_flag = false;
    try t.expect(!streamedTowerOffByDefault(&cfg));
    model_settings.vision_flag = null;
    cfg.overrides.vision = false;
    try t.expect(!streamedTowerOffByDefault(&cfg));
    cfg.overrides.vision = null;
    cfg.expert_streaming = false;
    try t.expect(!streamedTowerOffByDefault(&cfg));
    cfg.expert_streaming = true;
    cfg.has_vision = false;
    try t.expect(!streamedTowerOffByDefault(&cfg));
    // DeepSeek-V4.1 streams WITH its tower, so there is nothing to name.
    var ds = model_mod.ModelConfig{ .has_vision = true, .expert_streaming = true, .model_type = "deepseek_v41" };
    try t.expect(!streamedTowerOffByDefault(&ds));
    model_settings.vision_flag = false;
    try t.expect(!streamedTowerOffByDefault(&ds));
}

/// A named refusal of a request's media: the status and the text the
/// surface's error sender ships.
pub const MediaFault = @import("scheduler/services.zig").MediaFault;

fn imageDecodeFault(pos: WirePos, reason: []const u8) MediaFault {
    return MediaFault.init(false, "{s}[{d}]: image could not be decoded: {s}", .{ pos.list, pos.index, reason });
}

fn imageCountFault(n_images: usize) MediaFault {
    return MediaFault.init(false, "the request carries {d} images; at most {d} are accepted", .{ n_images, chat_mod.MAX_REQUEST_IMAGES });
}

inline fn base64ValidMask16(v: @Vector(16, u8)) @Vector(16, u1) {
    const V16 = @Vector(16, u8);
    const M16 = @Vector(16, u1);
    // Bit 5 (0x20) maps 'A'..'Z' (0x41..0x5A) onto 'a'..'z' (0x61..0x7A) with no false positives in 0x00..0xFF.
    const is_alpha: M16 = @bitCast(((v | @as(V16, @splat(0x20))) -% @as(V16, @splat('a'))) <= @as(V16, @splat(25)));
    const is_digit: M16 = @bitCast((v -% @as(V16, @splat('0'))) <= @as(V16, @splat(9)));
    const is_plus: M16 = @bitCast(v == @as(V16, @splat('+')));
    const is_slash: M16 = @bitCast(v == @as(V16, @splat('/')));
    const is_eq: M16 = @bitCast(v == @as(V16, @splat('=')));
    return is_alpha | is_digit | is_plus | is_slash | is_eq;
}

/// True when every byte of `b64` is in the standard base64 alphabet (`A-Z`, `a-z`, `0-9`, `+`, `/`, `=`).
fn isBase64PayloadValid(b64: []const u8) bool {
    const V16 = @Vector(16, u8);
    const B16 = @Vector(16, bool);
    var i: usize = 0;
    while (i + 64 <= b64.len) : (i += 64) {
        const m0 = base64ValidMask16(b64[i..][0..16].*);
        const m1 = base64ValidMask16(b64[i + 16 ..][0..16].*);
        const m2 = base64ValidMask16(b64[i + 32 ..][0..16].*);
        const m3 = base64ValidMask16(b64[i + 48 ..][0..16].*);
        const valid: B16 = @bitCast((m0 & m1) & (m2 & m3));
        if (!@reduce(.And, valid)) return false;
    }
    while (i + 16 <= b64.len) : (i += 16) {
        const v: V16 = b64[i..][0..16].*;
        const valid: B16 = @bitCast(base64ValidMask16(v));
        if (!@reduce(.And, valid)) return false;
    }
    while (i < b64.len) : (i += 1) {
        const c = b64[i];
        if (!std.ascii.isAlphanumeric(c) and c != '+' and c != '/' and c != '=') return false;
    }
    return true;
}

/// The longest RFC 2397 data URL header a served media block can carry:
/// `data:` + a MIME type + `;`-separated parameters (`;base64` is the only one
/// this codebase accepts) up to the first `,`.
pub const MAX_DATA_URL_HEADER: usize = 256;

/// The offset of the `;base64,` marker that ends a data URL's header. The scan is
/// bounded to `MAX_DATA_URL_HEADER` bytes, so a malformed 128 MiB
/// `data:image/png,...` URL with no `;base64,` never costs a linear walk of the
/// payload. A marker past the bound is not a data URL this codebase decodes
/// (no MIME type and parameters fit in front of it).
fn base64Marker(url: []const u8) ?usize {
    return std.mem.indexOf(u8, url[0..@min(url.len, MAX_DATA_URL_HEADER)], ";base64,");
}

/// Why an image URL did not decode, in words a client can act on.
fn imageRejectReason(url: []const u8) []const u8 {
    if (!std.mem.startsWith(u8, url, "data:")) return "remote URLs are not fetched; send a base64 data URL (data:image/jpeg|png|gif|bmp|webp;base64,...)";
    const sep = base64Marker(url) orelse return "the data URL is not base64 (data:image/jpeg|png|gif|bmp|webp;base64,...)";
    if (!isBase64PayloadValid(url[sep + 8 ..])) return "the base64 payload is malformed";
    return "the payload is not a readable JPEG, PNG, GIF, BMP or WebP image";
}

pub fn responsesMediaRefusal(pi: *const responses_mod.ParsedInput) ?MediaFault {
    if (pi.n_images > chat_mod.MAX_REQUEST_IMAGES) return imageCountFault(pi.n_images);
    const f = pi.media_fault orelse return null;
    return switch (f.kind) {
        .undecodable_image => imageDecodeFault(.{ .list = "input", .index = f.item }, f.reason),
        .unsupported_audio => MediaFault.init(false, "input[{d}]: input_audio is not supported by this model", .{f.item}),
    };
}

/// `responses.ImageUrlDecoder`: decode into `list`, or say why not.
pub fn decodeImageUrlInto(allocator: std.mem.Allocator, list: *std.ArrayList(chat_mod.ImageData), url: []const u8, vp: chat_mod.VisionPreproc) ?[]const u8 {
    if (!arch_media.servesMode(vp.mode)) return "image_url is not supported by this model";
    return appendImageUrlContentWithReason(allocator, list, url, .auto, vp);
}

pub const ImageDetailParse = union(enum) {
    ok: chat_mod.ImageDetail,
    invalid: []const u8,
};

pub const invalid_image_detail_reason = "image_url.detail must be \"low\", \"high\", or \"auto\"";

pub fn parseImageDetail(val: ?std.json.Value) ImageDetailParse {
    const v = val orelse return .{ .ok = .auto };
    if (v == .null) return .{ .ok = .auto };
    if (v != .string) return .{ .invalid = invalid_image_detail_reason };
    if (std.mem.eql(u8, v.string, "auto")) return .{ .ok = .auto };
    if (std.mem.eql(u8, v.string, "low")) return .{ .ok = .low };
    if (std.mem.eql(u8, v.string, "high")) return .{ .ok = .high };
    return .{ .invalid = invalid_image_detail_reason };
}

pub fn openAiImageDetail(part: std.json.Value) ImageDetailParse {
    const img = part.object.get("image_url") orelse return .{ .ok = .auto };
    return switch (img) {
        .object => |o| parseImageDetail(o.get("detail")),
        else => .{ .ok = .auto },
    };
}

pub fn openAiImageUrl(part: std.json.Value) ?[]const u8 {
    const img = part.object.get("image_url") orelse return null;
    return switch (img) {
        .string => |s| s,
        .object => |o| if (o.get("url")) |u| (if (u == .string) u.string else null) else null,
        else => null,
    };
}

/// Every message's images and videos in the order the template renders their
/// placeholders: message order, each message's own order within a kind.
const FlatMedia = struct {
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

pub fn flattenMedia(allocator: std.mem.Allocator, messages: []const chat_mod.Message) !FlatMedia {
    var n_images: usize = 0;
    var n_videos: usize = 0;
    var has_audio = false;
    for (messages) |m| {
        if (m.images) |imgs| n_images += imgs.len;
        if (m.videos) |vids| n_videos += vids.len;
        if (m.audio != null) has_audio = true;
    }
    const images = try allocator.alloc(chat_mod.ImageData, n_images);
    errdefer allocator.free(images);
    const videos = try allocator.alloc(chat_mod.VideoData, n_videos);
    errdefer allocator.free(videos);
    const order = try allocator.alloc(chat_mod.MediaPart.Kind, n_images + n_videos);
    errdefer allocator.free(order);
    var next_image: usize = 0;
    var next_video: usize = 0;
    var next_order: usize = 0;
    for (messages) |m| {
        const mi = if (m.images) |imgs| imgs.len else 0;
        const mv = if (m.videos) |vids| vids.len else 0;
        if (m.images) |imgs| {
            @memcpy(images[next_image..][0..imgs.len], imgs);
            next_image += imgs.len;
        }
        if (m.videos) |vids| {
            @memcpy(videos[next_video..][0..vids.len], vids);
            next_video += vids.len;
        }
        if (mi + mv == 0) continue;
        var used_parts = false;
        if (m.media_parts) |parts| {
            var pi: usize = 0;
            var pv: usize = 0;
            for (parts) |p| switch (p.kind) {
                .image => pi += 1,
                .video => pv += 1,
            };
            if (pi == mi and pv == mv) {
                for (parts) |p| {
                    order[next_order] = p.kind;
                    next_order += 1;
                }
                used_parts = true;
            }
        }
        if (!used_parts) {
            for (0..mi) |_| {
                order[next_order] = .image;
                next_order += 1;
            }
            for (0..mv) |_| {
                order[next_order] = .video;
                next_order += 1;
            }
        }
    }
    return .{ .images = images, .videos = videos, .order = order, .has_audio = has_audio };
}

/// A media kind the loaded model cannot encode is refused by name, never
/// answered from the text alone.
fn mediaKindRefusal(messages: []const chat_mod.Message, flat: FlatMedia, has_tower: bool, streamed_tower_off: bool) ?MediaFault {
    if (!has_tower) return MediaFault.init(false, "{s}", .{mediaRejectReason(messages, streamed_tower_off).?});
    if (flat.has_audio) return MediaFault.init(false, "input_audio is not supported by this model: its tower encodes images and video only", .{});
    return null;
}

/// GPU bytes a request's media encode peaks at: the largest block's tower scratch
/// (a video's block is one temporal group, `forwardVideo` evaluates each alone),
/// every block's f32 pixels, and three bf16 copies of the soft-token rows.
pub fn visionEncodeBill(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) struct { bytes: u64, largest_group_patches: u64 } {
    const in = mediaInputs(config, images, videos);
    return .{ .bytes = arch_media.encodeBillFor(config, in.worst, in.input_bytes, rows), .largest_group_patches = in.worst };
}

/// The largest block's patches, and every block's f32 pixels as the host holds them for the encode (decoded, whatever
/// the request sent).
pub fn mediaInputs(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData) struct { worst: u64, input_bytes: u64 } {
    var worst: u64 = 0;
    var input_bytes: u64 = 0;
    const patch_bytes: u64 = 3 * @as(u64, config.qv_temporal_patch) * config.qv_patch * config.qv_patch * 4;
    for (images) |im| {
        const patches = @as(u64, im.grid_h) * im.grid_w;
        worst = @max(worst, patches);
        input_bytes += @max(im.pixels.len, patches * patch_bytes);
    }
    for (videos) |vd| {
        const patches = @as(u64, vd.grid_h) * vd.grid_w;
        worst = @max(worst, patches);
        input_bytes += @max(vd.pixels.len, @as(u64, vd.grid_t) * patches * patch_bytes);
    }
    return .{ .worst = worst, .input_bytes = input_bytes };
}

pub fn visionEncodeBillBytes(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) u64 {
    return visionEncodeBill(config, images, videos, rows).bytes;
}

/// What `services.vision.encode_available` reads on the inference thread, right before an encode.
pub fn visionEncodeAvailable(config: *const model_mod.ModelConfig) u64 {
    return prefillHeadroomNow(config, 0);
}

/// One media block of the expanded prompt, in prompt order.
const PlacedMedia = struct { kind: chat_mod.MediaPart.Kind, start: usize, rows: usize, token_len: usize = 0 };

const MediaPlacement = struct {
    ids: []u32,
    items: []PlacedMedia,
    rows: usize,

    pub fn deinit(self: *MediaPlacement, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
        allocator.free(self.items);
    }
};

/// How many image / video placeholders the rendered prompt holds: one pad
/// token per block, which `placeMedia` expands.
fn countMediaPlaceholders(ids: []const u32, config: *const model_mod.ModelConfig) struct { images: usize, videos: usize } {
    const count_img = config.image_token_id > 0;
    const count_vid = config.video_token_id > 0;
    if (!count_img and !count_vid) return .{ .images = 0, .videos = 0 };
    const V = @Vector(media_lanes, u32);
    const img: V = @splat(config.image_token_id);
    const vid: V = @splat(config.video_token_id);
    var images: usize = 0;
    var videos: usize = 0;
    var i: usize = 0;
    while (i + media_lanes <= ids.len) : (i += media_lanes) {
        const v: V = ids[i..][0..media_lanes].*;
        if (count_img) images += @popCount(@as(u16, @bitCast(v == img)));
        if (count_vid) videos += @popCount(@as(u16, @bitCast(v == vid)));
    }
    while (i < ids.len) : (i += 1) {
        if (count_img and ids[i] == config.image_token_id) images += 1;
        if (count_vid and ids[i] == config.video_token_id) videos += 1;
    }
    return .{ .images = images, .videos = videos };
}

fn archExpandImage(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u32),
    items: *std.ArrayList(PlacedMedia),
    config: *const model_mod.ModelConfig,
    tokenizer: ?*const Tokenizer,
    im: chat_mod.ImageData,
    token: u32,
) !?usize {
    inline for (comptime std.meta.tags(arch_registry.Tag)) |tag| {
        const M = arch_registry.Mod(tag).media;
        if (M.claims(config)) {
            if (comptime @hasDecl(M, "expandImage")) {
                return try M.expandImage(allocator, out, items, config, tokenizer, im, token);
            }
            return null;
        }
    }
    return null;
}

fn archDecodeTilePayload(allocator: std.mem.Allocator, encoded: []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.ImageData {
    inline for (comptime std.meta.tags(arch_registry.Tag)) |tag| {
        const M = arch_registry.Mod(tag).media;
        if (M.mode == vp.mode) {
            if (comptime @hasDecl(M, "decodeTilePayload")) return M.decodeTilePayload(allocator, encoded, vp);
            return null;
        }
    }
    return null;
}

fn archExpandImageTiles(
    allocator: std.mem.Allocator,
    config: *const model_mod.ModelConfig,
    flat_images: []const chat_mod.ImageData,
    out_images: *std.ArrayList(chat_mod.ImageData),
    owned_buffers: *std.ArrayList([]u8),
    user_idx_map: *std.ArrayList(usize),
    bad_image: *usize,
) !bool {
    inline for (comptime std.meta.tags(arch_registry.Tag)) |tag| {
        const M = arch_registry.Mod(tag).media;
        if (M.claims(config)) {
            if (comptime @hasDecl(M, "expandRgbToTileImages") and @hasDecl(M, "needsTileExpansion")) {
                const vp = M.preproc(config);
                // `needsTileExpansion` plans the image's patch grid, so its answer
                // is kept for the second pass rather than recomputed per image.
                const needs = allocator.alloc(bool, flat_images.len) catch return error.OutOfMemory;
                defer allocator.free(needs);
                var any_needs = false;
                for (flat_images, 0..) |im, i| {
                    needs[i] = M.needsTileExpansion(vp, im);
                    any_needs = any_needs or needs[i];
                }
                if (!any_needs) return false;
                for (flat_images, 0..) |im, ui| {
                    if (!needs[ui]) {
                        try out_images.append(allocator, im);
                        try user_idx_map.append(allocator, ui);
                        continue;
                    }
                    if (!im.undecoded) {
                        bad_image.* = ui;
                        return error.ImageUndecodable;
                    }
                    const started = monotonicNs();
                    const rgb = decodeRgbOwned(allocator, im.pixels) orelse {
                        media_decode_ns += monotonicNs() - started;
                        bad_image.* = ui;
                        return error.ImageUndecodable;
                    };
                    defer rgb.deinit(allocator);
                    if (rgb.w != im.width or rgb.h != im.height) {
                        media_decode_ns += monotonicNs() - started;
                        bad_image.* = ui;
                        return error.ImageUndecodable;
                    }
                    const n_tiles = M.expandRgbToTileImages(allocator, rgb.rgb, rgb.h, rgb.w, vp, out_images, owned_buffers) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => {
                            media_decode_ns += monotonicNs() - started;
                            bad_image.* = ui;
                            return error.ImageUndecodable;
                        },
                    };
                    media_decode_ns += monotonicNs() - started;
                    try user_idx_map.appendNTimes(allocator, ui, n_tiles);
                }
                return true;
            }
            return false;
        }
    }
    return false;
}

/// Expand each template placeholder to its block's run of pad tokens: the
/// k-th image pad takes `images[k]`, the k-th video pad `videos[k]`. The
/// caller has checked the counts match (`countMediaPlaceholders`).
fn placeMedia(
    allocator: std.mem.Allocator,
    ids: []const u32,
    config: *const model_mod.ModelConfig,
    images: []const chat_mod.ImageData,
    videos: []const chat_mod.VideoData,
    order: []const chat_mod.MediaPart.Kind,
    tokenizer: ?*const Tokenizer,
) !MediaPlacement {
    const vp = visionPreprocFromConfig(config);
    const merge = vp.merge;
    const shared_placeholder = config.video_token_id == 0 and videos.len > 0 and arch_media.hasVideo(vp);
    var out = std.ArrayList(u32).empty;
    errdefer out.deinit(allocator);
    var items = std.ArrayList(PlacedMedia).empty;
    errdefer items.deinit(allocator);
    var next_image: usize = 0;
    var next_video: usize = 0;
    var rows_total: usize = 0;
    var run: usize = 0; // start of the current placeholder-free run
    const V = @Vector(media_lanes, u32);
    const img: V = @splat(config.image_token_id);
    const vid: V = @splat(config.video_token_id);
    const has_img = config.image_token_id > 0;
    const has_vid = config.video_token_id > 0;
    var i: usize = 0;
    while (i < ids.len) {
        // The placeholder-free run up to the next placeholder is one bulk copy.
        var hit: usize = ids.len;
        while (i + media_lanes <= ids.len) : (i += media_lanes) {
            const v: V = ids[i..][0..media_lanes].*;
            var m: @Vector(media_lanes, u1) = @splat(0);
            if (has_img) m |= @bitCast(v == img);
            if (has_vid) m |= @bitCast(v == vid);
            const mb: @Vector(media_lanes, bool) = @bitCast(m);
            if (std.simd.firstTrue(mb)) |lane| {
                hit = i + lane;
                break;
            }
        }
        if (hit == ids.len) {
            while (i < ids.len) : (i += 1) {
                if ((has_img and ids[i] == config.image_token_id) or (has_vid and ids[i] == config.video_token_id)) {
                    hit = i;
                    break;
                }
            }
        }
        if (hit > run) try out.appendSlice(allocator, ids[run..hit]);
        if (hit >= ids.len) break;
        const t = ids[hit];
        const is_video_tok = has_vid and t == config.video_token_id;
        const treat_as_video = is_video_tok or (shared_placeholder and blk: {
            const idx = next_image + next_video;
            if (idx < order.len) break :blk order[idx] == .video;
            break :blk next_image >= images.len;
        });
        if (!treat_as_video) {
            const im = images[next_image];
            next_image += 1;
            // A gridless (fixed-square) tower has no per-image row count here.
            if (im.grid_h == 0) return error.MediaLayoutUnsupported;
            if (try archExpandImage(allocator, &out, &items, config, tokenizer, im, t)) |rows| {
                rows_total += rows;
            } else {
                const rows = arch_media.imageRows(config, merge, im.grid_h, im.grid_w);
                try items.append(allocator, .{ .kind = .image, .start = out.items.len, .rows = rows, .token_len = rows });
                try out.appendNTimes(allocator, t, rows);
                rows_total += rows;
            }
        } else {
            const vd = videos[next_video];
            next_video += 1;
            const rows = @as(usize, vd.grid_t) * arch_media.imageRows(config, merge, vd.grid_h, vd.grid_w);
            const before = out.items.len;
            try arch_media.expandVideo(allocator, &out, config, tokenizer, vd, rows, t);
            try items.append(allocator, .{ .kind = .video, .start = before, .rows = rows, .token_len = out.items.len - before });
            rows_total += rows;
        }
        i = hit + 1;
        run = i;
    }
    const owned_ids = try out.toOwnedSlice(allocator);
    errdefer allocator.free(owned_ids);
    return .{ .ids = owned_ids, .items = try items.toOwnedSlice(allocator), .rows = rows_total };
}

/// Prefix-cache identity of a request's media: per block in prompt order, a
/// content-addressed hash of that block and every block before it (kind, rows,
/// token_len, dims, and pixels — invariant to pre-respell `start` offset).
fn mediaChain(
    allocator: std.mem.Allocator,
    placed: []const PlacedMedia,
    images: []const chat_mod.ImageData,
    videos: []const chat_mod.VideoData,
    window: ?*vision_queue.ImageDecodeWindow,
) ![]prefix_cache_mod.MediaSpan {
    const out = try allocator.alloc(prefix_cache_mod.MediaSpan, placed.len);
    errdefer allocator.free(out);
    // A bf16 tower and the requantized one give other rows for the same pixels.
    var prev: u64 = if (vision_common.vision_bf16) 0x5ec0de_bf16 else 0x5ec0de_a8;
    var next_image: usize = 0;
    var next_video: usize = 0;
    for (placed, out) |p, *span| {
        var h = std.hash.Wyhash.init(prev);
        const kind_byte: u8 = @backingInt(p.kind);
        h.update(&.{kind_byte});
        h.update(std.mem.asBytes(&p.rows));
        h.update(std.mem.asBytes(&p.token_len));
        switch (p.kind) {
            .image => {
                // An undecoded image is keyed by the pixels its decode makes, a window of them at a time.
                const im = images[next_image];
                const at = next_image;
                const px: vision_queue.VisionImagePixels = if (window) |w|
                    w.view(at) orelse return error.ImageUndecodable
                else
                    .{ .pixels = im.pixels, .width = im.width, .height = im.height, .grid_h = im.grid_h, .grid_w = im.grid_w };
                defer if (window) |w| w.release(at);
                next_image += 1;
                h.update(std.mem.asBytes(&px.width));
                h.update(std.mem.asBytes(&px.height));
                h.update(std.mem.asBytes(&px.grid_h));
                h.update(std.mem.asBytes(&px.grid_w));
                h.update(px.pixels);
            },
            .video => {
                const vd = videos[next_video];
                next_video += 1;
                h.update(std.mem.asBytes(&vd.grid_t));
                h.update(std.mem.asBytes(&vd.grid_h));
                h.update(std.mem.asBytes(&vd.grid_w));
                h.update(std.mem.asBytes(&vd.fps));
                h.update(vd.pixels);
            },
        }
        prev = h.final() | 1;
        span.* = .{ .start = p.start, .len = p.token_len, .key = prev };
    }
    return out;
}

/// `mediaChain` over a request whose images may still be files: each is decoded for its key, a window
/// at a time, and the pixels are freed as soon as the key has taken them. The encode decodes again.
fn keyMedia(
    allocator: std.mem.Allocator,
    config: *const model_mod.ModelConfig,
    placed: []const PlacedMedia,
    images: []const chat_mod.ImageData,
    videos: []const chat_mod.VideoData,
    bad_image: *usize,
) ![]prefix_cache_mod.MediaSpan {
    const views = try allocator.alloc(vision_queue.VisionImagePixels, images.len);
    defer allocator.free(views);
    var any_undecoded = false;
    for (images, views) |im, *v| {
        v.* = .{ .pixels = im.pixels, .width = im.width, .height = im.height, .grid_h = im.grid_h, .grid_w = im.grid_w, .undecoded = im.undecoded };
        any_undecoded = any_undecoded or im.undecoded;
    }
    if (!any_undecoded) return mediaChain(allocator, placed, images, videos, null);
    key_window_gate.acquire();
    defer key_window_gate.release();
    var window = vision_queue.ImageDecodeWindow{ .allocator = allocator, .config = config, .decode = &decodeEncodedImage, .images = views };
    defer window.deinit();
    defer media_decode_ns += window.decode_ns;
    return mediaChain(allocator, placed, images, videos, &window) catch |err| {
        bad_image.* = window.failed;
        return err;
    };
}

/// What a request's media hands its slot. Whatever the slot has not taken is
/// freed by `deinit`.
pub const PreparedMedia = struct {
    deferred: ?*vision_queue.DeferredMedia = null,
    chain: []const prefix_cache_mod.MediaSpan = &.{},
    /// Lazy expanded tile payloads borrowed by `deferred.images` (kept alive until `ArmedRequest.deinit`).
    owned_tiles: [][]u8 = &.{},

    pub fn deinit(self: *PreparedMedia, allocator: std.mem.Allocator) void {
        if (self.deferred) |d| d.deinit();
        for (self.owned_tiles) |b| allocator.free(b);
        allocator.free(self.owned_tiles);
        allocator.free(self.chain);
        self.* = .{};
    }
};

const MediaOutcome = union(enum) { ready: PreparedMedia, refused: MediaFault };

/// The CPU half of `prepareRequestMedia`: the request-shape refusals and the placeholder
/// expansion, so count_tokens counts the rows a prefill would hold without running the tower.
pub fn placeRequestMedia(allocator: std.mem.Allocator, lm: *LoadedModel, messages: []const chat_mod.Message, flat: FlatMedia, ids: []const u32) !union(enum) { placed: MediaPlacement, refused: MediaFault } {
    const config = lm.config.?;
    if (mediaKindRefusal(messages, flat, lm.vision_encoder != null, streamedTowerOffByDefault(config))) |fault| return .{ .refused = fault };
    const found = countMediaPlaceholders(ids, config);
    const shared_placeholder = config.video_token_id == 0 and flat.videos.len > 0 and arch_media.hasVideo(visionPreprocFromConfig(config));
    const counts_match = if (shared_placeholder)
        (found.images == flat.images.len + flat.videos.len and found.videos == 0)
    else
        (found.images == flat.images.len and found.videos == flat.videos.len);
    if (!counts_match) {
        return .{ .refused = MediaFault.init(false, "the rendered prompt holds {d} image and {d} video placeholders for {d} images and {d} videos (media in a system message, or placeholder text in the content)", .{ found.images, found.videos, flat.images.len, flat.videos.len }) };
    }
    if (pastPlanRefusal(config, flat.images)) |fault| return .{ .refused = fault };
    const placed = placeMedia(allocator, ids, config, flat.images, flat.videos, flat.order, lm.tokenizer.?) catch |err| switch (err) {
        error.MediaLayoutUnsupported => return .{ .refused = MediaFault.init(false, "this model's vision tower cannot place images inside a conversation", .{}) },
        else => return err,
    };
    return .{ .placed = placed };
}

/// An image past the most patches the arch's encode is planned for (`arch_media.imagePastPlan`), refused by name.
pub fn pastPlanRefusal(config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData) ?MediaFault {
    const i = arch_media.imagePastPlan(config, images) orelse return null;
    const most = arch_media.maxImagePatches(visionPreprocFromConfig(config));
    return MediaFault.init(false, "image {d} resizes to {d} x {d} patches, past the {d} this model's tower encodes: send a less elongated image", .{ i + 1, images[i].grid_h, images[i].grid_w, most });
}

/// Place every message's media at its template placeholder, refuse by name
/// what cannot be served and key it for the prefix cache. The slot encodes it
/// once the prefix restore says which blocks it still needs. On `.ready`,
/// `ids` holds the expanded prompt.
pub fn prepareRequestMedia(
    allocator: std.mem.Allocator,
    lm: *LoadedModel,
    messages: []const chat_mod.Message,
    ids: *[]u32,
    ctx_limit: usize,
) !MediaOutcome {
    var flat = try flattenMedia(allocator, messages);
    defer flat.deinit(allocator);
    if (flat.images.len == 0 and flat.videos.len == 0 and !flat.has_audio) return .{ .ready = .{} };
    const config = lm.config.?;
    var placed = switch (try placeRequestMedia(allocator, lm, messages, flat, ids.*)) {
        .placed => |p| p,
        .refused => |fault| return .{ .refused = fault },
    };
    defer placed.deinit(allocator);
    if (placed.ids.len >= ctx_limit) {
        return .{ .refused = MediaFault.init(false, "prompt ({d} tokens, {d} of them from {d} images and {d} videos) exceeds the {d}-token context", .{ placed.ids.len, placed.rows, flat.images.len, flat.videos.len, ctx_limit }) };
    }
    var expanded_images = std.ArrayList(chat_mod.ImageData).empty;
    defer expanded_images.deinit(allocator);
    var tile_bufs = std.ArrayList([]u8).empty;
    defer {
        for (tile_bufs.items) |b| allocator.free(b);
        tile_bufs.deinit(allocator);
    }
    var tile_user_idx = std.ArrayList(usize).empty;
    defer tile_user_idx.deinit(allocator);
    var bad_image: usize = 0;
    const has_expanded = archExpandImageTiles(allocator, config, flat.images, &expanded_images, &tile_bufs, &tile_user_idx, &bad_image) catch |err| switch (err) {
        error.ImageUndecodable => return .{ .refused = MediaFault.init(false, "image {d} could not be decoded: the payload is not a readable JPEG, PNG, GIF, BMP or WebP image", .{bad_image + 1}) },
        else => return err,
    };
    const key_images: []const chat_mod.ImageData = if (has_expanded) expanded_images.items else flat.images;
    const chain = keyMedia(allocator, config, placed.items, key_images, flat.videos, &bad_image) catch |err| switch (err) {
        error.ImageUndecodable => {
            const user_idx = if (has_expanded and bad_image < tile_user_idx.items.len) tile_user_idx.items[bad_image] else bad_image;
            return .{ .refused = MediaFault.init(false, "image {d} could not be decoded: the payload is not a readable JPEG, PNG, GIF, BMP or WebP image", .{user_idx + 1}) };
        },
        else => return err,
    };
    var ready: PreparedMedia = .{ .chain = chain };
    errdefer ready.deinit(allocator);
    ready.owned_tiles = try tile_bufs.toOwnedSlice(allocator);

    log.info("Multimodal: processing {d} image(s), {d} video(s)\n", .{ flat.images.len, flat.videos.len });
    const images = try allocator.dupe(chat_mod.ImageData, key_images);
    errdefer allocator.free(images);
    const videos = try allocator.dupe(chat_mod.VideoData, flat.videos);
    errdefer allocator.free(videos);
    const blocks = try allocator.alloc(vision_queue.MediaBlock, placed.items.len);
    errdefer allocator.free(blocks);
    for (placed.items, blocks) |p, *blk| blk.* = .{ .kind = p.kind, .rows = p.rows };
    const deferred = try allocator.create(vision_queue.DeferredMedia);
    deferred.* = .{ .allocator = allocator, .images = images, .videos = videos, .blocks = blocks, .decode_ns = takeMediaDecodeNs() };
    ready.deferred = deferred;
    log.info("  Multimodal: {d} soft tokens placed in a {d}-token prompt\n", .{ placed.rows, placed.ids.len });

    allocator.free(ids.*);
    ids.* = placed.ids;
    placed.ids = placed.ids[0..0];
    return .{ .ready = ready };
}

/// Image decode time this connection thread has spent since the last request took it.
threadlocal var media_decode_ns: u64 = 0;

fn takeMediaDecodeNs() u64 {
    defer media_decode_ns = 0;
    return media_decode_ns;
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Decode an `input_audio.data` payload into raw float32-LE PCM samples for a
/// unified audio embedder. Accepts a bare base64 string or a
/// `data:audio/...;base64,...` URL. The decoded bytes are interpreted as
/// little-endian float32 mono samples at 16 kHz (the client resamples). Returns
/// null on decode failure or a non-multiple-of-4 byte length.
fn parseAudioContent(allocator: std.mem.Allocator, data: []const u8) ?chat_mod.AudioData {
    const b64 = if (base64Marker(data)) |sep| data[sep + 8 ..] else data;
    const decoded_size = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return null;
    if (decoded_size == 0 or decoded_size % 4 != 0) return null;
    const raw_buf = allocator.alloc(u8, decoded_size) catch return null;
    std.base64.standard.Decoder.decode(raw_buf, b64) catch {
        allocator.free(raw_buf);
        return null;
    };
    return .{ .samples = raw_buf };
}

/// Decode an image content URL into the processor's pixel buffer. Supports:
///   data:image/jpeg|png|webp|...;base64,... (decoded via macOS ImageIO for
///   JPEG / > 2 MiB PNG, stb_image for small PNG / GIF / BMP / fallback, and
///   Sushi's pure-Zig WebP decoder (`webp.o`) for WebP, then resized via Sushi's Pillow-exact resampler).
/// Returns null on any decode failure (caller treats as missing image).
/// Derive per-request image preprocessing params from the loaded model config.
pub fn visionPreprocFromConfig(config: *const model_mod.ModelConfig) chat_mod.VisionPreproc {
    return arch_media.preproc(config);
}

test "visionPreprocFromConfig threads each tower's processor bounds" {
    try std.testing.expectEqual(.none, visionPreprocFromConfig(&.{}).mode);

    const qwen_config: model_mod.ModelConfig = .{
        .qwen_vision = true,
        .qv_patch = 14,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
        .qv_min_pixels = 65536,
        .qv_max_pixels = 16777216,
    };
    if (arch_media.claimed(&qwen_config)) {
        const qwen = visionPreprocFromConfig(&qwen_config);
        try std.testing.expect(arch_media.modeNamed("qwen") == qwen.mode);
        try std.testing.expectEqual(@as(u32, 14), qwen.patch);
        try std.testing.expectEqual(@as(u32, 2), qwen.tps);
        try std.testing.expectEqual(@as(u32, 2), qwen.merge);
        try std.testing.expectEqual(@as(u32, 65536), qwen.min_pixels);
        try std.testing.expectEqual(@as(u32, 16777216), qwen.max_pixels);
    }

    const mimo_config: model_mod.ModelConfig = .{
        .mimo_vision = true,
        .qv_patch = 16,
        .qv_temporal_patch = 2,
        .qv_merge = 2,
        .qv_min_pixels = 8192,
        .qv_max_pixels = 8388608,
    };
    if (arch_media.claimed(&mimo_config)) {
        const mimo = visionPreprocFromConfig(&mimo_config);
        try std.testing.expect(arch_media.modeNamed("mimo") == mimo.mode);
        try std.testing.expectEqual(@as(u32, 8192), mimo.min_pixels);
        try std.testing.expectEqual(@as(u32, 8388608), mimo.max_pixels);
    }

    if (arch_media.testConfig("step5_vl")) |step5_config| {
        const step5 = visionPreprocFromConfig(&step5_config);
        try std.testing.expect(arch_media.modeNamed("step5") == step5.mode);
        try std.testing.expectEqual(@as(u32, 14), step5.patch);
        try std.testing.expectEqual(@as(u32, 1), step5.tps);
        try std.testing.expectEqual(@as(u32, 4), step5.merge);
        try std.testing.expectEqual(@as(u32, 728 * 728), step5.min_pixels);
        try std.testing.expectEqual(@as(u32, 728 * 728), step5.max_pixels);
    }
}

test "an x-mlx-pixels payload is refused by every served processor" {
    // Live crash 2026-08-11: a client preprocessed images into a fixed-square
    // `x-mlx-pixels` buffer unless it recognised the arch, so a patch-grid model got
    // one. That buffer carries NO patch grid, so the encode routed to the SigLIP
    // `forward` — whose weights are null sentinels on a patch-grid encoder —
    // and killed the server. The original image is unrecoverable from it (already
    // resized and normalized), so the only honest answer is to refuse the block.
    const url = "data:image/x-mlx-pixels;base64,AAAAAM3MzD3NzEw+mpmZPs3MzD4AAAA/mpkZPzMzMz/NzEw/ZmZmPwAAgD/NzIw/";
    try std.testing.expect(parseImageUrlContent(std.testing.allocator, url, .{}) == null);

    for ([_]chat_mod.VisionPreproc{ .{ .mode = arch_media.modeNamed("mimo") orelse .none }, .{ .mode = arch_media.modeNamed("qwen") orelse .none } }) |vp| {
        if (!arch_media.servesMode(vp.mode)) continue;
        try std.testing.expect(parseImageUrlContent(std.testing.allocator, url, vp) == null);
    }
}

/// Maximum source image width or height accepted before decoding (matches `STBI_MAX_DIMENSIONS`).
pub const MAX_IMAGE_EDGE: u32 = 16384;

/// Maximum source image area accepted before decoding (64 MiPx = 256 MiB RGBA8 / 192 MiB RGB8).
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;

/// Maximum frame count accepted for one `video_url` block and across all videos in one request.
pub const MAX_VIDEO_FRAMES: usize = 256;
pub const MAX_REQUEST_VIDEO_FRAMES: usize = 256;

/// Maximum cumulative source pixels across all frames of one `video_url` block before decoding.
pub const MAX_VIDEO_SOURCE_PIXELS: u64 = 256 * 1024 * 1024;

/// Maximum cumulative resized output pixels (`grid_t * tps * rh * rw`, ~384 MiB f32) across videos in one request.
pub const MAX_VIDEO_OUTPUT_PIXELS: u64 = 32 * 1024 * 1024;

/// Maximum decoded container byte size for `video_url: { url: "data:video/...;base64,..." }` (128 MiB).
pub const MAX_VIDEO_CONTAINER_BYTES: usize = 128 * 1024 * 1024;

/// Maximum total decoded frame bytes `decodeVideoUrlContentChecked` keeps from its
/// header pass for the pixel pass. Frames are JPEG/PNG data URLs, so this bounds
/// the cache without ever forcing a second base64 decode of a frame that fits it.
pub const MAX_VIDEO_FRAME_CACHE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum frames sampled from an inline container video when `fps` is omitted.
pub const DEFAULT_VIDEO_CONTAINER_MAX_FRAMES: u32 = 32;

/// Overall monotonic wall-clock deadline (ms) for AVFoundation container track loading and frame extraction (`H3-03`).
pub const VIDEO_EXTRACT_DEADLINE_MS: u64 = 60_000;

/// Minimum transient decode gate charge per inline video container (`H-01`: bounds concurrent
/// compressed-video decodes at <= 2 under `MAX_CONCURRENT_DECODE_BYTES` even for tiny high-res H.264/HEVC streams).
pub const MIN_VIDEO_CONTAINER_GATE_BYTES: u64 = 256 * 1024 * 1024;

fn videoContainerGateBytes(container_len: usize) u64 {
    return @min(MAX_CONCURRENT_DECODE_BYTES, @max(@as(u64, container_len) *| 4, MIN_VIDEO_CONTAINER_GATE_BYTES));
}

/// Cumulative source-pixel cap paired with `gate_bytes` (`H3-01`); `sushi_extract_video_frames` also enforces
/// `total_rgb + scratch_rgba <= gate_bytes` directly so transient working set never exceeds the gate charge.
fn videoContainerMaxTotalPixels(gate_bytes: u64) u64 {
    return @min(MAX_VIDEO_SOURCE_PIXELS, gate_bytes / 3);
}

const SushiVideoFrames = extern struct {
    rgb: ?[*]u8 = null,
    width: u32 = 0,
    height: u32 = 0,
    count: u32 = 0,
    duration_sec: f64 = 0,
    status: i32 = 0,
};

extern "c" fn sushi_extract_video_frames(
    data: [*]const u8,
    data_len: usize,
    ext: [*:0]const u8,
    requested_fps: f64,
    max_frames: u32,
    default_max_frames: u32,
    max_target_side: u32,
    max_edge: u32,
    max_frame_pixels: u64,
    max_total_pixels: u64,
    max_working_set_bytes: u64,
    max_extract_ms: u64,
    out: *SushiVideoFrames,
) i32;

extern "c" fn sushi_video_clamp_timeout_ms(deadline_ms: i64, now_ms: i64, cap_ms: i64) i64;

extern "c" fn sushi_free_video_frames(frames: *SushiVideoFrames) void;

const SUSHI_VIDEO_OK: i32 = 0;
const SUSHI_VIDEO_ERR_TOO_MANY_FRAMES: i32 = -2;
const SUSHI_VIDEO_ERR_FRAME_TOO_LARGE: i32 = -3;
const SUSHI_VIDEO_ERR_PIXEL_BUDGET: i32 = -4;

/// Process-wide ceiling on concurrent transient source decode bytes across all worker threads.
pub const MAX_CONCURRENT_DECODE_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum concurrent `keyMedia` decode windows running before scheduler admission.
pub const MAX_CONCURRENT_KEY_WINDOWS: usize = 2;

const image_oversize_reason = "image dimensions exceed the 16384 px / 64 MP limit";

/// Process-wide concurrency and working-set byte gate for CPU image decoding.
/// Keeps concurrent HTTP connection threads (before scheduler admission) and multi-worker
/// decode windows from allocating multi-GiB RGBA/RGB buffers simultaneously.
pub const DecodeGate = struct {
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    active_workers: usize = 0,
    active_bytes: u64 = 0,
    peak_workers: usize = 0,
    peak_bytes: u64 = 0,
    max_workers: usize = vision_queue.decode_workers,
    max_bytes: u64 = MAX_CONCURRENT_DECODE_BYTES,

    pub fn acquire(self: *DecodeGate, bytes: u64) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (self.active_workers >= self.max_workers or
            (self.active_workers > 0 and self.active_bytes +| bytes > self.max_bytes))
        {
            self.cv.waitUncancelable(io, &self.mu);
        }
        self.active_workers += 1;
        self.active_bytes +|= bytes;
        if (self.active_workers > self.peak_workers) self.peak_workers = self.active_workers;
        if (self.active_bytes > self.peak_bytes) self.peak_bytes = self.active_bytes;
    }

    pub fn release(self: *DecodeGate, bytes: u64) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.active_workers -= 1;
        self.active_bytes -|= bytes;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }
};

const KeyWindowGate = struct {
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    active: usize = 0,
    max_active: usize = MAX_CONCURRENT_KEY_WINDOWS,

    fn acquire(self: *KeyWindowGate) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (self.active >= self.max_active) self.cv.waitUncancelable(io, &self.mu);
        self.active += 1;
    }

    fn release(self: *KeyWindowGate) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.active -= 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }
};

var media_decode_gate: DecodeGate = .{};
var key_window_gate: KeyWindowGate = .{};

const ImageCodec = enum { stb, webp };
const ImageHeader = struct {
    codec: ImageCodec,
    w: u32,
    h: u32,
    has_alpha: bool = false,
    can_have_alpha: bool = false,
};
const ImageHeaderResult = union(enum) { ok: ImageHeader, too_large, unreadable };
const ImageUrlOutcome = union(enum) { ok: chat_mod.ImageData, too_large, unreadable };

fn imageDimsWithinCap(w: u32, h: u32) bool {
    if (w == 0 or h == 0 or w > MAX_IMAGE_EDGE or h > MAX_IMAGE_EDGE) return false;
    return @as(u64, w) * @as(u64, h) <= MAX_IMAGE_PIXELS;
}

/// Inspects raw PNG/GIF/BMP/JPEG header dimensions when `stbi_info_from_memory`
/// rejected an oversized image (e.g. `STBI_MAX_DIMENSIONS`), so callers return a specific 400 reason.
/// WebP headers (including oversized VP8X) are parsed authoritatively by `webp.getInfo`.
fn headerExceedsImageCap(encoded: []const u8) bool {
    // PNG: 8-byte signature + 4-byte length (13) + "IHDR" + BE u32 w + BE u32 h.
    if (encoded.len >= 24 and
        std.mem.eql(u8, encoded[0..8], &.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a }) and
        std.mem.eql(u8, encoded[12..16], "IHDR"))
    {
        const w = std.mem.readInt(u32, encoded[16..20], .big);
        const h = std.mem.readInt(u32, encoded[20..24], .big);
        if (w > 0 and h > 0 and !imageDimsWithinCap(w, h)) return true;
    }
    // GIF87a / GIF89a: 6B sig + LE u16 w + LE u16 h.
    if (encoded.len >= 10 and
        (std.mem.eql(u8, encoded[0..6], "GIF87a") or std.mem.eql(u8, encoded[0..6], "GIF89a")))
    {
        const w: u32 = std.mem.readInt(u16, encoded[6..8], .little);
        const h: u32 = std.mem.readInt(u16, encoded[8..10], .little);
        if (w > 0 and h > 0 and !imageDimsWithinCap(w, h)) return true;
    }
    // BMP: "BM" + 12B file header + DIB header (>= 40B) + LE i32 w + LE i32 h.
    if (encoded.len >= 26 and encoded[0] == 'B' and encoded[1] == 'M' and
        std.mem.readInt(u32, encoded[14..18], .little) >= 40)
    {
        const w_i = std.mem.readInt(i32, encoded[18..22], .little);
        const h_i = std.mem.readInt(i32, encoded[22..26], .little);
        if (w_i > 0 and h_i != 0 and h_i != std.math.minInt(i32)) {
            const w: u32 = @intCast(w_i);
            const h: u32 = @intCast(@abs(h_i));
            if (!imageDimsWithinCap(w, h)) return true;
        }
    }
    // JPEG: SOI (FF D8) followed by marker segments until SOF0/SOF1/SOF2 (FF C0/C1/C2).
    if (encoded.len >= 11 and encoded[0] == 0xff and encoded[1] == 0xd8) {
        var i: usize = 2;
        var markers: usize = 0;
        while (i + 1 < encoded.len and markers < 128) : (markers += 1) {
            if (encoded[i] != 0xff) break;
            while (i < encoded.len and encoded[i] == 0xff) i += 1;
            if (i >= encoded.len) break;
            const marker = encoded[i];
            i += 1;
            if (marker == 0xd9 or marker == 0xda) break; // EOI or SOS
            if (marker == 0x01 or (marker >= 0xd0 and marker <= 0xd7)) continue; // standalone
            if (i + 2 > encoded.len) break;
            const seg_len: usize = std.mem.readInt(u16, encoded[i..][0..2], .big);
            if (seg_len < 2 or i + seg_len > encoded.len) break;
            if ((marker == 0xc0 or marker == 0xc1 or marker == 0xc2) and seg_len >= 7) {
                const h: u32 = std.mem.readInt(u16, encoded[i + 3 ..][0..2], .big);
                const w: u32 = std.mem.readInt(u16, encoded[i + 5 ..][0..2], .big);
                if (w > 0 and h > 0 and !imageDimsWithinCap(w, h)) return true;
                break;
            }
            i += seg_len;
        }
    }
    return false;
}

/// Probe image header dimensions without allocating pixel buffers, enforcing edge and megapixel caps.
fn probeImageHeader(encoded: []const u8) ImageHeaderResult {
    if (encoded.len == 0 or encoded.len > std.math.maxInt(c_int)) return .unreadable;
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    if (stb.stbi_info_from_memory(encoded.ptr, @intCast(encoded.len), &w, &h, &channels) != 0) {
        if (w <= 0 or h <= 0) return .unreadable;
        const uw: u32 = @intCast(w);
        const uh: u32 = @intCast(h);
        if (!imageDimsWithinCap(uw, uh)) return .too_large;
        return .{ .ok = .{ .codec = .stb, .w = uw, .h = uh } };
    }
    if (webp.getInfo(encoded)) |info| {
        if (info.width == 0 or info.height == 0) return .unreadable;
        if (!imageDimsWithinCap(info.width, info.height)) return .too_large;
        return .{ .ok = .{
            .codec = .webp,
            .w = info.width,
            .h = info.height,
            .has_alpha = info.has_alpha,
            .can_have_alpha = info.can_have_alpha,
        } };
    }
    if (headerExceedsImageCap(encoded)) return .too_large;
    return .unreadable;
}

pub fn parseImageUrlContent(allocator: std.mem.Allocator, url: []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.ImageData {
    return switch (parseImageUrlContentResult(allocator, url, vp)) {
        .ok => |img| img,
        else => null,
    };
}

fn parseImageUrlContentResult(allocator: std.mem.Allocator, url: []const u8, vp: chat_mod.VisionPreproc) ImageUrlOutcome {
    const sep = base64Marker(url) orelse return .unreadable;
    const b64_data = url[sep + 8 ..];
    const decoded_size = std.base64.standard.Decoder.calcSizeForSlice(b64_data) catch return .unreadable;
    const raw_buf = allocator.alloc(u8, decoded_size) catch return .unreadable;
    std.base64.standard.Decoder.decode(raw_buf, b64_data) catch {
        allocator.free(raw_buf);
        return .unreadable;
    };

    const mime = url[0..sep];
    if (std.mem.eql(u8, mime, "data:image/x-mlx-pixels")) {
        // A retired client-side preprocessing format: float32 CHW pixels with no
        // patch grid and no recoverable source image. No served processor takes
        // it, so the block is refused by name rather than handed to an encoder.
        log.warn("Dropping x-mlx-pixels image: {s} takes no preprocessed pixels (send the encoded image instead)\n", .{@tagName(vp.mode)});
        allocator.free(raw_buf);
        return .unreadable;
    }

    if (std.mem.startsWith(u8, mime, "data:image/")) {
        // JPEG/PNG/GIF/BMP/WebP — probe header before allocating decode buffers, then
        // decode + resize + convert to the processor's pixel_values.
        defer allocator.free(raw_buf);
        switch (probeImageHeader(raw_buf)) {
            .too_large => return .too_large,
            .unreadable => return .unreadable,
            .ok => {},
        }
        const started = monotonicNs();
        const img = decodeImageToPixels(allocator, raw_buf, vp);
        media_decode_ns += monotonicNs() - started;
        return if (img) |i| .{ .ok = i } else .unreadable;
    }

    allocator.free(raw_buf);
    return .unreadable;
}

/// The one heap buffer every decoded media entry carries. `ImageData` and
/// `VideoData` spell it `pixels`, `AudioData` spells it `samples`; a fourth
/// modality that spells it something else fails to COMPILE here rather than
/// leaking quietly.
inline fn mediaBuffer(item: anytype) []const u8 {
    return if (@hasField(@TypeOf(item), "pixels")) item.pixels else item.samples;
}

fn isDecodedImageMime(mime: []const u8) bool {
    return std.mem.startsWith(u8, mime, "data:image/") and !std.mem.eql(u8, mime, "data:image/x-mlx-pixels");
}

/// The pixel size of a JPEG/PNG/GIF/BMP/WebP file, read from its header and bounded by
/// `MAX_IMAGE_EDGE` and `MAX_IMAGE_PIXELS`: stb first, as the decode tries them.
fn imageHeaderSize(encoded: []const u8) ?struct { w: u32, h: u32 } {
    return switch (probeImageHeader(encoded)) {
        .ok => |hdr| .{ .w = hdr.w, .h = hdr.h },
        else => null,
    };
}

/// An image the tower will decode later: its file bytes and the plan the decode reaches, so the request
/// holds the compressed size and the prompt still places the rows of the grid.
fn planEncodedImage(allocator: std.mem.Allocator, b64: []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.ImageData {
    return switch (planEncodedImageResult(allocator, b64, vp)) {
        .ok => |img| img,
        else => null,
    };
}

fn planEncodedImageResult(allocator: std.mem.Allocator, b64: []const u8, vp: chat_mod.VisionPreproc) ImageUrlOutcome {
    const started = monotonicNs();
    defer media_decode_ns += monotonicNs() - started;
    const size = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return .unreadable;
    const raw = allocator.alloc(u8, size) catch return .unreadable;
    var kept = false;
    defer if (!kept) allocator.free(raw);
    std.base64.standard.Decoder.decode(raw, b64) catch return .unreadable;
    const dims = switch (probeImageHeader(raw)) {
        .ok => |hdr| hdr,
        .too_large => return .too_large,
        .unreadable => return .unreadable,
    };
    const plan = arch_media.planImage(vp, dims.w, dims.h) orelse return .unreadable;
    kept = true;
    return .{ .ok = .{ .pixels = raw, .width = plan.width, .height = plan.height, .grid_h = plan.grid_h, .grid_w = plan.grid_w, .undecoded = true } };
}

/// The tower-time decode of an `undecoded` image (`services.vision.image_decode`).
pub fn decodeEncodedImage(allocator: std.mem.Allocator, encoded: []const u8, config: *const model_mod.ModelConfig) ?chat_mod.ImageData {
    return decodeImageToPixels(allocator, encoded, visionPreprocFromConfig(config));
}

/// One `image_url` as the request holds it: a patch-grid tower's JPEG/PNG/GIF/BMP/WebP stays encoded until its
/// tower call, anything else decodes here.
fn imageUrlContent(allocator: std.mem.Allocator, url: []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.ImageData {
    return switch (imageUrlContentResult(allocator, url, vp)) {
        .ok => |img| img,
        else => null,
    };
}

fn imageUrlContentResult(allocator: std.mem.Allocator, url: []const u8, vp: chat_mod.VisionPreproc) ImageUrlOutcome {
    if (vp.mode != .none) if (base64Marker(url)) |sep| {
        if (isDecodedImageMime(url[0..sep])) return planEncodedImageResult(allocator, url[sep + 8 ..], vp);
    };
    return parseImageUrlContentResult(allocator, url, vp);
}

/// One modality's decoded entries, grouped per message. Slots are INDICES, not
/// pointers: opening another slot may grow the backing list and move every
/// `ArrayList` header, while the buffers those headers point at stay put.
fn MediaBag(comptime T: type) type {
    return struct {
        const Self = @This();
        lists: std.ArrayList(std.ArrayList(T)) = .empty,

        fn open(self: *Self, allocator: std.mem.Allocator) !usize {
            try self.lists.append(allocator, .empty);
            return self.lists.items.len - 1;
        }

        fn at(self: *Self, slot: usize) *std.ArrayList(T) {
            return &self.lists.items[slot];
        }

        /// Borrowed view for a `chat_mod.Message` field. Null when nothing
        /// decoded, so a message with no media keeps a null field rather than
        /// an empty slice (every downstream reader tests the optional).
        fn slice(self: *Self, slot: usize) ?[]const T {
            const l = self.lists.items[slot];
            return if (l.items.len == 0) null else l.items;
        }

        fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.lists.items) |*l| {
                for (l.items) |item| allocator.free(mediaBuffer(item));
                l.deinit(allocator);
            }
            self.lists.deinit(allocator);
        }
    };
}

/// Every image / video / audio buffer decoded out of ONE request body, owned in
/// ONE place.
///
/// `chat_mod.Message.images/videos/audio` BORROW these slices — the handler
/// hands the message a view and keeps ownership here — so the `defer
/// messages.deinit(allocator)` every handler already has, which frees the
/// Message array and nothing it points at, can never be the whole story. Both
/// `handleChatCompletions` and the Anthropic `/v1/messages` handler used to
/// hand-roll a local list per message and `toOwnedSlice` it into the Message,
/// which leaked the full decoded CHW buffer of every image (megabytes each) on
/// the SUCCESS path and on every return after the parse loop.
///
/// Ownership is by PROVENANCE: a list only ever comes from `openImages` /
/// `openVideos` / `openAudio`, and is owned from its first append — so a `try`
/// between the decode and the message append cannot leak either, and a new
/// early return cannot leak by omission. A handler takes media lists from here only:
/// a media list of its own is never freed.
pub const RequestMedia = struct {
    allocator: std.mem.Allocator,
    image_bag: MediaBag(chat_mod.ImageData) = .{},
    video_bag: MediaBag(chat_mod.VideoData) = .{},
    audio_bag: MediaBag(chat_mod.AudioData) = .{},
    part_lists: std.ArrayList([]chat_mod.MediaPart) = .empty,
    /// Images the body names anywhere, decoded or not.
    n_images: usize = 0,
    /// Video frames accepted across every `video_url` block in this request.
    n_video_frames: usize = 0,
    /// Resized output pixels accumulated across every `video_url` block in this request.
    video_output_pixels: u64 = 0,
    /// The first media part that did not decode.
    fault: ?MediaFault = null,
    /// Whether the loaded model encodes `input_audio`; otherwise the part is refused.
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

    /// Decode `url` into image slot `slot`. Past the image limit or after a
    /// fault nothing more decodes: the request is refused either way.
    pub fn addImage(self: *RequestMedia, slot: usize, url: ?[]const u8, vp: chat_mod.VisionPreproc, pos: WirePos) bool {
        return self.addImageWithDetail(slot, url, .auto, vp, pos);
    }

    pub fn addImageWithDetail(self: *RequestMedia, slot: usize, url: ?[]const u8, detail: chat_mod.ImageDetail, vp: chat_mod.VisionPreproc, pos: WirePos) bool {
        self.n_images += 1;
        if (self.n_images > chat_mod.MAX_REQUEST_IMAGES or self.fault != null) return false;
        if (!arch_media.servesMode(vp.mode)) {
            self.fault = MediaFault.init(false, "{s}[{d}]: image_url is not supported by this model", .{ pos.list, pos.index });
            return false;
        }
        const u = url orelse {
            self.fault = imageDecodeFault(pos, "the part carries no image URL or base64 data");
            return false;
        };
        if (appendImageUrlContentWithReason(self.allocator, self.images(slot), u, detail, vp)) |reason| {
            self.fault = imageDecodeFault(pos, reason);
            return false;
        }
        return true;
    }

    pub fn addVideo(self: *RequestMedia, slot: usize, frame_urls: []const []const u8, vp: chat_mod.VisionPreproc, pos: WirePos) bool {
        if (self.fault != null) return false;
        if (!arch_media.hasVideo(vp)) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video_url is not supported by this model", .{ pos.list, pos.index });
            return false;
        }
        if (frame_urls.len > MAX_VIDEO_FRAMES or self.n_video_frames +| frame_urls.len > MAX_REQUEST_VIDEO_FRAMES) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video has too many frames; at most {d} frames are accepted", .{ pos.list, pos.index, MAX_REQUEST_VIDEO_FRAMES });
            return false;
        }
        const remaining_out = MAX_VIDEO_OUTPUT_PIXELS -| self.video_output_pixels;
        switch (decodeVideoUrlContentChecked(self.allocator, frame_urls, vp, remaining_out)) {
            .ok => |res| {
                self.videos(slot).append(self.allocator, res.video) catch {
                    self.allocator.free(res.video.pixels);
                    self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: its frames must be base64 image data URLs of one size", .{ pos.list, pos.index });
                    return false;
                };
                self.n_video_frames += frame_urls.len;
                self.video_output_pixels +|= res.output_pixels;
                return true;
            },
            .too_many_frames => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video has too many frames; at most {d} frames are accepted", .{ pos.list, pos.index, MAX_VIDEO_FRAMES });
                return false;
            },
            .frame_too_large => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video frame could not be decoded: {s}", .{ pos.list, pos.index, image_oversize_reason });
                return false;
            },
            .pixel_budget_exceeded => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video exceeds the decoded pixel budget; send fewer or smaller frames", .{ pos.list, pos.index });
                return false;
            },
            .unreadable => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: its frames must be base64 image data URLs of one size", .{ pos.list, pos.index });
                return false;
            },
        }
    }

    pub fn addVideoUrl(self: *RequestMedia, slot: usize, url: []const u8, explicit_fps: ?f64, vp: chat_mod.VisionPreproc, pos: WirePos) bool {
        if (self.fault != null) return false;
        if (!arch_media.hasVideo(vp)) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video_url is not supported by this model", .{ pos.list, pos.index });
            return false;
        }
        const parsed_url = switch (parseVideoDataUrl(url)) {
            .ok => |p| p,
            .err => |reason| {
                self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: {s}", .{ pos.list, pos.index, reason });
                return false;
            },
        };
        const remaining_frames = MAX_REQUEST_VIDEO_FRAMES -| self.n_video_frames;
        if (remaining_frames == 0) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video has too many frames; at most {d} frames are accepted", .{ pos.list, pos.index, MAX_REQUEST_VIDEO_FRAMES });
            return false;
        }
        const remaining_out = MAX_VIDEO_OUTPUT_PIXELS -| self.video_output_pixels;
        if (remaining_out == 0) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video exceeds the decoded pixel budget; send fewer or smaller frames", .{ pos.list, pos.index });
            return false;
        }
        const decoded_size = std.base64.standard.Decoder.calcSizeForSlice(parsed_url.b64) catch {
            self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: the base64 payload is malformed", .{ pos.list, pos.index });
            return false;
        };
        if (decoded_size == 0) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: the payload is empty", .{ pos.list, pos.index });
            return false;
        }
        if (decoded_size > MAX_VIDEO_CONTAINER_BYTES) {
            self.fault = MediaFault.init(false, "{s}[{d}]: video container exceeds the {d} MiB limit", .{ pos.list, pos.index, MAX_VIDEO_CONTAINER_BYTES >> 20 });
            return false;
        }
        const raw = self.allocator.alloc(u8, decoded_size) catch {
            self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: container allocation failed", .{ pos.list, pos.index });
            return false;
        };
        defer self.allocator.free(raw);
        std.base64.standard.Decoder.decode(raw, parsed_url.b64) catch {
            self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: the base64 payload is malformed", .{ pos.list, pos.index });
            return false;
        };
        const frame_cap: u32 = @intCast(@min(MAX_VIDEO_FRAMES, remaining_frames));
        switch (decodeVideoContainerChecked(self.allocator, raw, parsed_url.ext, explicit_fps, frame_cap, vp, remaining_out)) {
            .ok => |res| {
                self.videos(slot).append(self.allocator, res.video) catch {
                    self.allocator.free(res.video.pixels);
                    self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: container decode failed", .{ pos.list, pos.index });
                    return false;
                };
                self.n_video_frames += res.frames;
                self.video_output_pixels +|= res.output_pixels;
                return true;
            },
            .too_many_frames => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video has too many frames; at most {d} frames are accepted", .{ pos.list, pos.index, MAX_REQUEST_VIDEO_FRAMES });
                return false;
            },
            .frame_too_large => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video frame could not be decoded: {s}", .{ pos.list, pos.index, image_oversize_reason });
                return false;
            },
            .pixel_budget_exceeded => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video exceeds the decoded pixel budget; send fewer or smaller frames", .{ pos.list, pos.index });
                return false;
            },
            .unreadable => {
                self.fault = MediaFault.init(false, "{s}[{d}]: video could not be decoded: payload is not a readable MP4, QuickTime, or Matroska video", .{ pos.list, pos.index });
                return false;
            },
        }
    }

    pub fn addAudio(self: *RequestMedia, slot: usize, data: ?[]const u8, pos: WirePos) void {
        if (self.fault != null) return;
        if (!self.accepts_audio) {
            self.fault = MediaFault.init(false, "{s}[{d}]: input_audio is not supported by this model", .{ pos.list, pos.index });
            return;
        }
        if (data) |d| if (parseAudioContent(self.allocator, d)) |aud| {
            self.audio(slot).append(self.allocator, aud) catch self.allocator.free(aud.samples);
            return;
        };
        self.fault = MediaFault.init(false, "{s}[{d}]: input_audio could not be decoded: data must be base64 float32 PCM", .{ pos.list, pos.index });
    }

    /// Take ownership of a message's placed parts; null when it placed none.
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
    fn images(self: *RequestMedia, slot: usize) *std.ArrayList(chat_mod.ImageData) {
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
    fn audio(self: *RequestMedia, slot: usize) *std.ArrayList(chat_mod.AudioData) {
        return self.audio_bag.at(slot);
    }
    pub fn audioSlice(self: *RequestMedia, slot: usize) ?[]const chat_mod.AudioData {
        return self.audio_bag.slice(slot);
    }
};

fn appendImageUrlContentWithReason(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.ImageData),
    url: []const u8,
    detail: chat_mod.ImageDetail,
    vp: chat_mod.VisionPreproc,
) ?[]const u8 {
    switch (imageUrlContentResult(allocator, url, vp)) {
        .ok => |img| {
            var out_img = img;
            out_img.detail = detail;
            list.append(allocator, out_img) catch {
                allocator.free(out_img.pixels);
                return imageRejectReason(url);
            };
            return null;
        },
        .too_large => return image_oversize_reason,
        .unreadable => return imageRejectReason(url),
    }
}

/// Decode one `image_url` into as many entries as the model's processor makes
/// of it. Returns false when nothing could be decoded (a remote
/// URL, bad base64, an unreadable payload) so the caller can refuse by name
/// instead of answering a prompt the image silently fell out of.
pub fn appendImageUrlContent(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.ImageData),
    url: []const u8,
    vp: chat_mod.VisionPreproc,
) bool {
    return appendImageUrlContentWithReason(allocator, list, url, .auto, vp) == null;
}

/// A decoded source image as packed RGB8, owned by `allocator`. One owner and
/// one free path — stb buffers are copied out and released here and WebP decodes
/// directly into caller-owned buffers, so callers do not juggle multiple deallocators.
const DecodedRgb = struct {
    rgb: []u8,
    w: u32,
    h: u32,

    fn deinit(self: DecodedRgb, allocator: std.mem.Allocator) void {
        allocator.free(self.rgb);
    }
};

/// Lanes per vector step in the media host fills below.
const media_lanes = 16;

/// Exact u16 `/ 255` by shift-add: `x / 255 == (x + 1 + (x >> 8)) >> 8` for
/// every `x` in [0, 65025], which covers the composite's whole numerator range
/// (`a*c + (255-a)*255 <= 255*255`).
inline fn div255(x: u16) u16 {
    return (x + 1 + (x >> 8)) >> 8;
}

inline fn div255v(x: @Vector(media_lanes, u16)) @Vector(media_lanes, u16) {
    const one: @Vector(media_lanes, u16) = @splat(1);
    const eight: @Vector(media_lanes, u4) = @splat(8);
    return (x + one + (x >> eight)) >> eight;
}

// Deinterleave masks over one 64-byte block of 16 RGBA pixels.
const rgba_r: [media_lanes]i32 = .{ 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60 };
const rgba_g: [media_lanes]i32 = .{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
const rgba_b: [media_lanes]i32 = .{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };
const rgba_a: [media_lanes]i32 = .{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63 };

/// `rg = {R0,G0,R1,G1,...}` from the R and G lanes.
const rgba_rg: [2 * media_lanes]i32 = blk: {
    var m: [2 * media_lanes]i32 = undefined;
    for (0..media_lanes) |i| {
        m[2 * i] = @intCast(i);
        m[2 * i + 1] = ~@as(i32, @intCast(i));
    }
    break :blk m;
};

/// `{R0,G0,B0,R1,G1,B1,...}` from `rg` (lanes 0..31) and the B lanes (32..47).
const rgba_out: [3 * media_lanes]i32 = blk: {
    var m: [3 * media_lanes]i32 = undefined;
    for (0..media_lanes) |i| {
        m[3 * i] = @intCast(2 * i);
        m[3 * i + 1] = @intCast(2 * i + 1);
        m[3 * i + 2] = ~@as(i32, @intCast(i));
    }
    break :blk m;
};

/// RGBA8 -> RGB8 alpha composite onto white, 16 pixels per step. `rgb` holds
/// `total_px * 3` bytes and `rgba` `total_px * 4`.
fn compositeRgbaOntoWhite(rgb: []u8, rgba: []const u8, total_px: usize) void {
    const V16u8 = @Vector(media_lanes, u8);
    const V16u16 = @Vector(media_lanes, u16);
    const V32u8 = @Vector(2 * media_lanes, u8);
    const V48u8 = @Vector(3 * media_lanes, u8);
    const c255: V16u16 = @splat(255);
    var i: usize = 0;
    while (i + media_lanes <= total_px) : (i += media_lanes) {
        const block: @Vector(4 * media_lanes, u8) = rgba[i * 4 ..][0 .. 4 * media_lanes].*;
        const r: V16u16 = @shuffle(u8, block, undefined, rgba_r);
        const g: V16u16 = @shuffle(u8, block, undefined, rgba_g);
        const b: V16u16 = @shuffle(u8, block, undefined, rgba_b);
        const a: V16u16 = @shuffle(u8, block, undefined, rgba_a);
        const white = (c255 - a) * c255;
        const ro: V16u8 = @intCast(div255v(a * r + white));
        const go: V16u8 = @intCast(div255v(a * g + white));
        const bo: V16u8 = @intCast(div255v(a * b + white));
        const rg: V32u8 = @shuffle(u8, ro, go, rgba_rg);
        const out: V48u8 = @shuffle(u8, rg, bo, rgba_out);
        rgb[i * 3 ..][0 .. 3 * media_lanes].* = out;
    }
    while (i < total_px) : (i += 1) {
        const a = @as(u16, rgba[i * 4 + 3]);
        const inv_a = 255 - a;
        rgb[i * 3 + 0] = @intCast(div255(a * @as(u16, rgba[i * 4 + 0]) + inv_a * 255));
        rgb[i * 3 + 1] = @intCast(div255(a * @as(u16, rgba[i * 4 + 1]) + inv_a * 255));
        rgb[i * 3 + 2] = @intCast(div255(a * @as(u16, rgba[i * 4 + 2]) + inv_a * 255));
    }
}

/// Pack RGBA8 / RGBX8 -> RGB8 (ignoring the 4th byte), 16 pixels per step.
/// `rgb` holds `total_px * 3` bytes and `rgba` `total_px * 4`.
fn packRgbaToRgb(rgb: []u8, rgba: []const u8, total_px: usize) void {
    const V16u8 = @Vector(media_lanes, u8);
    const V32u8 = @Vector(2 * media_lanes, u8);
    const V48u8 = @Vector(3 * media_lanes, u8);
    var i: usize = 0;
    while (i + media_lanes <= total_px) : (i += media_lanes) {
        const block: @Vector(4 * media_lanes, u8) = rgba[i * 4 ..][0 .. 4 * media_lanes].*;
        const r: V16u8 = @shuffle(u8, block, undefined, rgba_r);
        const g: V16u8 = @shuffle(u8, block, undefined, rgba_g);
        const b: V16u8 = @shuffle(u8, block, undefined, rgba_b);
        const rg: V32u8 = @shuffle(u8, r, g, rgba_rg);
        const out: V48u8 = @shuffle(u8, rg, b, rgba_out);
        rgb[i * 3 ..][0 .. 3 * media_lanes].* = out;
    }
    while (i < total_px) : (i += 1) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
}

/// Minimum encoded PNG payload size (2 MiB) to route PNG decoding through macOS
/// ImageIO instead of stb_image. Typical UI/document PNGs (<= 2 MiB) decode
/// 2.0-2.2x faster in stb_image, whereas large photographic PNGs (> 2 MiB)
/// decode ~1.6x faster in ImageIO.
const LARGE_PNG_IMAGEIO_THRESHOLD: usize = 2 * 1024 * 1024;

const ImageIoKind = enum { jpeg, large_png };

const ImageIoDecodeResult = union(enum) {
    ok: DecodedRgb,
    too_large,
    fallback,
};

fn isJpegMagic(encoded: []const u8) bool {
    return encoded.len >= 3 and encoded[0] == 0xff and encoded[1] == 0xd8 and encoded[2] == 0xff;
}

fn isPngMagic(encoded: []const u8) bool {
    return encoded.len >= 8 and std.mem.eql(u8, encoded[0..8], &.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a });
}

fn selectImageIoKind(encoded: []const u8) ?ImageIoKind {
    if (comptime builtin.os.tag != .macos) return null;
    if (isJpegMagic(encoded)) return .jpeg;
    if (isPngMagic(encoded) and encoded.len > LARGE_PNG_IMAGEIO_THRESHOLD) return .large_png;
    return null;
}

/// Validates basic JPEG structural completeness in O(segments): walks markers from SOI (`FF D8`)
/// past length-prefixed segments (such as EXIF/APP1 blocks containing embedded thumbnail `FF D9`
/// markers) to SOS (`FF DA`), then verifies the payload ends with EOI (`FF D9`) ignoring trailing
/// zero padding. Returns false on truncated or non-standard trailing payloads so ImageIO falls back
/// to `stb_image` instead of silently returning an untouched all-black bitmap.
fn jpegHasCompleteFraming(encoded: []const u8) bool {
    if (encoded.len < 4 or encoded[0] != 0xFF or encoded[1] != 0xD8) return false;
    var pos: usize = 2;
    while (pos < encoded.len) {
        if (encoded[pos] != 0xFF) return false;
        while (pos < encoded.len and encoded[pos] == 0xFF) : (pos += 1) {}
        if (pos >= encoded.len) return false;
        const marker = encoded[pos];
        pos += 1;
        // Stuffed byte outside entropy scan or premature EOI before any scan.
        if (marker == 0x00 or marker == 0xD9) return false;
        // Standalone markers without a 2-byte length field (SOI, TEM, RST0..RST7).
        if (marker == 0xD8 or marker == 0x01 or (marker >= 0xD0 and marker <= 0xD7)) continue;
        if (pos + 2 > encoded.len) return false;
        const seg_len: usize = std.mem.readInt(u16, encoded[pos..][0..2], .big);
        if (seg_len < 2 or pos + seg_len > encoded.len) return false;
        pos += seg_len;
        if (marker == 0xDA) {
            var end: usize = encoded.len;
            while (end > pos and encoded[end - 1] == 0x00) : (end -= 1) {}
            return end >= pos + 2 and encoded[end - 2] == 0xFF and encoded[end - 1] == 0xD9;
        }
    }
    return false;
}

/// Validates PNG chunk framing, critical CRCs, zlib header, and `IEND` completeness in O(chunks)
/// before invoking macOS ImageIO on `.large_png`. Only non-interlaced 8-bit RGB/RGBA PNGs pass
/// (matching the fast path's supported pixel layouts); interlaced, corrupted-CRC, truncated, or
/// missing-`IEND` inputs return false so the caller cleanly falls back to `stb_image`.
fn pngHasCompleteFraming(encoded: []const u8) bool {
    const iend_crc: u32 = 0xAE426082; // IEEE CRC-32 of "IEND"
    if (!isPngMagic(encoded) or encoded.len < 8 + 25 + 12) return false;

    var pos: usize = 8;
    var first = true;
    var saw_idat = false;
    var idat_closed = false;
    var saw_iend = false;
    var idat_total: usize = 0;
    var zlib_hdr: [2]u8 = .{ 0, 0 };

    while (pos < encoded.len) {
        if (encoded.len - pos < 12) return false;
        const chunk_len: usize = std.mem.readInt(u32, encoded[pos..][0..4], .big);
        if (chunk_len > 0x7FFF_FFFF or chunk_len > encoded.len - pos - 12) return false;
        const ctype = encoded[pos + 4 ..][0..4];
        const data = encoded[pos + 8 ..][0..chunk_len];
        const want_crc = std.mem.readInt(u32, encoded[pos + 8 + chunk_len ..][0..4], .big);

        if (first) {
            first = false;
            if (!std.mem.eql(u8, ctype, "IHDR") or chunk_len != 13) return false;
            if (std.hash.Crc32.hash(encoded[pos + 4 .. pos + 8 + chunk_len]) != want_crc) return false;
            const ihdr_w = std.mem.readInt(u32, data[0..4], .big);
            const ihdr_h = std.mem.readInt(u32, data[4..8], .big);
            const bit_depth = data[8];
            const color_type = data[9];
            const compression = data[10];
            const filter = data[11];
            const interlace = data[12];
            if (ihdr_w == 0 or ihdr_h == 0) return false;
            if (compression != 0 or filter != 0 or interlace != 0) return false;
            if (bit_depth != 8 or (color_type != 2 and color_type != 6)) return false;
        } else if (std.mem.eql(u8, ctype, "CgBI") or std.mem.eql(u8, ctype, "IHDR")) {
            return false;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            if (idat_closed) return false;
            saw_idat = true;
            if (std.hash.Crc32.hash(encoded[pos + 4 .. pos + 8 + chunk_len]) != want_crc) return false;
            if (idat_total < 2 and chunk_len > 0) {
                const take = @min(2 - idat_total, chunk_len);
                @memcpy(zlib_hdr[idat_total .. idat_total + take], data[0..take]);
            }
            idat_total += chunk_len;
        } else {
            if (saw_idat) idat_closed = true;
            if (std.mem.eql(u8, ctype, "IEND")) {
                if (chunk_len != 0 or want_crc != iend_crc) return false;
                saw_iend = true;
                break;
            }
        }
        pos += 12 + chunk_len;
    }

    if (!saw_iend or !saw_idat or idat_total < 6) return false;
    const cmf = zlib_hdr[0];
    const flg = zlib_hdr[1];
    if ((cmf & 0x0F) != 8 or (cmf >> 4) > 7) return false;
    if ((flg & 0x20) != 0) return false;
    if ((@as(u16, cmf) * 256 + flg) % 31 != 0) return false;
    return true;
}

/// macOS-only ImageIO (`CGImageSource` + `CGBitmapContext`) decode path.
/// Only referenced inside `comptime builtin.os.tag == .macos` so non-macOS
/// targets never analyze or link Apple frameworks.
const macos_imageio = struct {
    const CFTypeRef = *const anyopaque;
    const CFAllocatorRef = ?*const anyopaque;
    const CFDataRef = *const anyopaque;
    const CFDictionaryRef = *const anyopaque;
    const CGImageSourceRef = *const anyopaque;
    const CGImageRef = *const anyopaque;
    const CGColorSpaceRef = *const anyopaque;
    const CGContextRef = *const anyopaque;
    const CGDataProviderRef = *const anyopaque;

    const CGPoint = extern struct { x: f64, y: f64 };
    const CGSize = extern struct { width: f64, height: f64 };
    const CGRect = extern struct { origin: CGPoint, size: CGSize };

    const kCFNumberSInt64Type: isize = 4;
    const kCGImageStatusComplete: i32 = 0;

    const kCGBitmapAlphaInfoMask: u32 = 0x1F;
    const kCGBitmapComponentInfoMask: u32 = 0xF00;
    const kCGBitmapByteOrderInfoMask: u32 = 0x7000;
    const kCGBitmapPixelFormatInfoMask: u32 = 0xF0000;

    const kCGImageAlphaNone: u32 = 0;
    const kCGImageAlphaLast: u32 = 3;
    const kCGImageAlphaNoneSkipLast: u32 = 5;
    const kCGImageComponentInteger: u32 = 0 << 8;
    const kCGImageByteOrderDefault: u32 = 0 << 12;
    const kCGImageByteOrder32Big: u32 = 4 << 12;
    const kCGImagePixelFormatPacked: u32 = 0 << 16;

    extern "c" const kCFAllocatorDefault: CFAllocatorRef;
    extern "c" const kCFAllocatorNull: CFAllocatorRef;
    extern "c" const kCFBooleanFalse: CFTypeRef;
    extern "c" const kCFTypeDictionaryKeyCallBacks: anyopaque;
    extern "c" const kCFTypeDictionaryValueCallBacks: anyopaque;
    extern "c" const kCGColorSpaceSRGB: CFTypeRef;
    extern "c" const kCGImageSourceShouldCache: CFTypeRef;
    extern "c" const kCGImagePropertyPixelWidth: CFTypeRef;
    extern "c" const kCGImagePropertyPixelHeight: CFTypeRef;

    extern "c" fn CFRelease(cf: CFTypeRef) void;
    extern "c" fn CFGetTypeID(cf: CFTypeRef) usize;
    extern "c" fn CFDataCreateWithBytesNoCopy(allocator: CFAllocatorRef, bytes: [*]const u8, length: isize, bytes_deallocator: CFAllocatorRef) ?CFDataRef;
    extern "c" fn CFDataGetLength(the_data: CFDataRef) isize;
    extern "c" fn CFDataGetBytePtr(the_data: CFDataRef) ?[*]const u8;
    extern "c" fn CFDictionaryCreate(
        allocator: CFAllocatorRef,
        keys: [*]const ?*const anyopaque,
        values: [*]const ?*const anyopaque,
        num_values: isize,
        key_callbacks: *const anyopaque,
        value_callbacks: *const anyopaque,
    ) ?CFDictionaryRef;
    extern "c" fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: ?*const anyopaque) ?*const anyopaque;
    extern "c" fn CFNumberGetTypeID() usize;
    extern "c" fn CFNumberGetValue(number: CFTypeRef, the_type: isize, value_ptr: *anyopaque) u8;

    extern "c" fn CGImageSourceCreateWithData(data: CFDataRef, options: ?CFDictionaryRef) ?CGImageSourceRef;
    extern "c" fn CGImageSourceGetCount(isrc: CGImageSourceRef) usize;
    extern "c" fn CGImageSourceGetStatus(isrc: CGImageSourceRef) i32;
    extern "c" fn CGImageSourceGetStatusAtIndex(isrc: CGImageSourceRef, index: usize) i32;
    extern "c" fn CGImageSourceCopyPropertiesAtIndex(isrc: CGImageSourceRef, index: usize, options: ?CFDictionaryRef) ?CFDictionaryRef;
    extern "c" fn CGImageSourceCreateImageAtIndex(isrc: CGImageSourceRef, index: usize, options: ?CFDictionaryRef) ?CGImageRef;

    extern "c" fn CGImageRelease(image: CGImageRef) void;
    extern "c" fn CGImageGetWidth(image: CGImageRef) usize;
    extern "c" fn CGImageGetHeight(image: CGImageRef) usize;
    extern "c" fn CGImageGetBitsPerComponent(image: CGImageRef) usize;
    extern "c" fn CGImageGetBitsPerPixel(image: CGImageRef) usize;
    extern "c" fn CGImageGetBytesPerRow(image: CGImageRef) usize;
    extern "c" fn CGImageGetBitmapInfo(image: CGImageRef) u32;
    extern "c" fn CGImageGetDataProvider(image: CGImageRef) ?CGDataProviderRef;
    extern "c" fn CGDataProviderCopyData(provider: CGDataProviderRef) ?CFDataRef;

    extern "c" fn CGColorSpaceCreateWithName(name: CFTypeRef) ?CGColorSpaceRef;
    extern "c" fn CGColorSpaceCreateDeviceRGB() ?CGColorSpaceRef;
    extern "c" fn CGColorSpaceRelease(space: CGColorSpaceRef) void;

    extern "c" fn CGBitmapContextCreate(
        data: ?*anyopaque,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: CGColorSpaceRef,
        bitmap_info: u32,
    ) ?CGContextRef;
    extern "c" fn CGContextDrawImage(ctx: CGContextRef, rect: CGRect, image: CGImageRef) void;
    extern "c" fn CGContextRelease(ctx: CGContextRef) void;

    fn cfDictPositiveInt(dict: CFDictionaryRef, key: CFTypeRef) ?u64 {
        const val = CFDictionaryGetValue(dict, key) orelse return null;
        if (CFGetTypeID(val) != CFNumberGetTypeID()) return null;
        var n: i64 = 0;
        if (CFNumberGetValue(val, kCFNumberSInt64Type, &n) == 0 or n <= 0) return null;
        return @intCast(n);
    }

    fn decode(
        allocator: std.mem.Allocator,
        encoded: []const u8,
        kind: ImageIoKind,
        expected_w: ?u32,
        expected_h: ?u32,
    ) ImageIoDecodeResult {
        if (encoded.len == 0 or encoded.len > std.math.maxInt(c_int)) return .fallback;
        switch (kind) {
            .jpeg => if (!jpegHasCompleteFraming(encoded)) return .fallback,
            .large_png => if (!pngHasCompleteFraming(encoded)) return .fallback,
        }

        const cf_data = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault,
            encoded.ptr,
            @intCast(encoded.len),
            kCFAllocatorNull,
        ) orelse return .fallback;
        defer CFRelease(cf_data);

        const src = CGImageSourceCreateWithData(cf_data, null) orelse return .fallback;
        defer CFRelease(src);

        if (CGImageSourceGetCount(src) == 0) return .fallback;
        if (CGImageSourceGetStatus(src) != kCGImageStatusComplete) return .fallback;

        // Disable ImageIO's global decoded-bitmap cache to keep server RSS bounded.
        const keys = [_]?*const anyopaque{kCGImageSourceShouldCache};
        const vals = [_]?*const anyopaque{kCFBooleanFalse};
        const opts = CFDictionaryCreate(
            kCFAllocatorDefault,
            &keys,
            &vals,
            1,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        ) orelse return .fallback;
        defer CFRelease(opts);

        // Enforce edge + megapixel DoS caps via metadata BEFORE creating the CGImage
        // or allocating any bitmap buffer.
        {
            const props = CGImageSourceCopyPropertiesAtIndex(src, 0, opts) orelse return .fallback;
            defer CFRelease(props);
            const pw = cfDictPositiveInt(props, kCGImagePropertyPixelWidth) orelse return .fallback;
            const ph = cfDictPositiveInt(props, kCGImagePropertyPixelHeight) orelse return .fallback;
            if (pw > MAX_IMAGE_EDGE or ph > MAX_IMAGE_EDGE) return .too_large;
            if (!imageDimsWithinCap(@intCast(pw), @intCast(ph))) return .too_large;
        }

        // Use CGImageSourceCreateImageAtIndex (not CreateThumbnailAtIndex with transform)
        // so EXIF orientation matches stb_image (raw unrotated pixel orientation).
        const cg_img = CGImageSourceCreateImageAtIndex(src, 0, opts) orelse return .fallback;
        defer CGImageRelease(cg_img);

        const cw = CGImageGetWidth(cg_img);
        const ch = CGImageGetHeight(cg_img);
        if (cw == 0 or ch == 0) return .fallback;
        if (cw > MAX_IMAGE_EDGE or ch > MAX_IMAGE_EDGE) return .too_large;
        const uw: u32 = @intCast(cw);
        const uh: u32 = @intCast(ch);
        if (!imageDimsWithinCap(uw, uh)) return .too_large;
        if (expected_w) |ew| if (uw != ew) return .fallback;
        if (expected_h) |eh| if (uh != eh) return .fallback;

        const total_px: usize = @intCast(@as(u64, uw) * @as(u64, uh));

        switch (kind) {
            .large_png => {
                // Direct raw provider read for large PNGs: avoids extra RGBA scratch,
                // avoids ICC drift, and preserves straight-alpha bit-exact parity (0 diff)
                // with stb_image via Sushi's compositeRgbaOntoWhite. Exotic formats
                // (16-bit, indexed, grayscale+alpha, premultiplied) fall back to stb_image.
                const bpc = CGImageGetBitsPerComponent(cg_img);
                const bpp = CGImageGetBitsPerPixel(cg_img);
                const bitmap_info = CGImageGetBitmapInfo(cg_img);
                const alpha_info = bitmap_info & kCGBitmapAlphaInfoMask;
                const comp_info = bitmap_info & kCGBitmapComponentInfoMask;
                const byte_order = bitmap_info & kCGBitmapByteOrderInfoMask;
                const pixel_fmt = bitmap_info & kCGBitmapPixelFormatInfoMask;
                const row_bytes = CGImageGetBytesPerRow(cg_img);

                if (bpc != 8 or comp_info != kCGImageComponentInteger or pixel_fmt != kCGImagePixelFormatPacked) return .fallback;
                if (byte_order != kCGImageByteOrderDefault and byte_order != kCGImageByteOrder32Big) return .fallback;

                const channels: usize = if (bpp == 24 and alpha_info == kCGImageAlphaNone)
                    3
                else if (bpp == 32 and (alpha_info == kCGImageAlphaLast or alpha_info == kCGImageAlphaNoneSkipLast))
                    4
                else
                    return .fallback;

                const min_row: usize = @as(usize, uw) * channels;
                if (row_bytes < min_row) return .fallback;

                const provider = CGImageGetDataProvider(cg_img) orelse return .fallback;
                const raw_data = CGDataProviderCopyData(provider) orelse return .fallback;
                defer CFRelease(raw_data);

                if (CGImageSourceGetStatusAtIndex(src, 0) != kCGImageStatusComplete) return .fallback;

                const raw_ptr = CFDataGetBytePtr(raw_data) orelse return .fallback;
                const raw_len_cf = CFDataGetLength(raw_data);
                if (raw_len_cf <= 0) return .fallback;
                const raw_len: usize = @intCast(raw_len_cf);
                const last_row_off = std.math.mul(usize, @as(usize, uh) - 1, row_bytes) catch return .fallback;
                const needed_len = std.math.add(usize, last_row_off, min_row) catch return .fallback;
                if (needed_len > raw_len) return .fallback;
                // macOS ImageIO can report kCGImageStatusComplete with zero-filled bottom rows
                // when a non-interlaced PNG's IDAT zlib stream is truncated even with valid CRCs
                // and a valid trailing IEND. Fall back to stb_image if the bottom scanline is
                // completely zeroed so truncated zlib is rejected (HTTP 400) while genuinely
                // all-zero bottom rows still decode identically via stb_image.
                if (std.mem.allEqual(u8, raw_ptr[last_row_off..][0..min_row], 0)) return .fallback;

                const rgb = allocator.alloc(u8, total_px * 3) catch return .fallback;
                const dst_row: usize = @as(usize, uw) * 3;
                if (channels == 3) {
                    if (row_bytes == min_row) {
                        @memcpy(rgb, raw_ptr[0 .. total_px * 3]);
                    } else {
                        for (0..uh) |y| {
                            @memcpy(rgb[y * dst_row ..][0..dst_row], raw_ptr[y * row_bytes ..][0..dst_row]);
                        }
                    }
                } else if (alpha_info == kCGImageAlphaLast) {
                    if (row_bytes == min_row) {
                        compositeRgbaOntoWhite(rgb, raw_ptr[0 .. total_px * 4], total_px);
                    } else {
                        for (0..uh) |y| {
                            compositeRgbaOntoWhite(rgb[y * dst_row ..][0..dst_row], raw_ptr[y * row_bytes ..][0..min_row], uw);
                        }
                    }
                } else {
                    if (row_bytes == min_row) {
                        packRgbaToRgb(rgb, raw_ptr[0 .. total_px * 4], total_px);
                    } else {
                        for (0..uh) |y| {
                            packRgbaToRgb(rgb[y * dst_row ..][0..dst_row], raw_ptr[y * row_bytes ..][0..min_row], uw);
                        }
                    }
                }
                return .{ .ok = .{ .rgb = rgb, .w = uw, .h = uh } };
            },
            .jpeg => {
                // AppleJPEG decodes directly into the CGBitmapContext buffer during
                // CGContextDrawImage (~2.8-3.0x faster than stb_image on 1080p/4K JPEG).
                // JPEG has no alpha channel, so kCGImageAlphaNoneSkipLast + kCGBlendModeCopy
                // overwrites every pixel cleanly without white-fill or alpha blending.
                const rgba = allocator.alignedAlloc(u8, .@"16", total_px * 4) catch return .fallback;
                defer allocator.free(rgba);
                // Zero-fill so a truncated JPEG scan that stops early cannot expose
                // uninitialized heap bytes in unread bottom rows.
                @memset(rgba, 0);

                const cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB) orelse
                    CGColorSpaceCreateDeviceRGB() orelse return .fallback;
                defer CGColorSpaceRelease(cs);

                // Use kCGImageByteOrderDefault | kCGImageAlphaNoneSkipLast (8bpc/32bpp
                // [R, G, B, X] in memory on macOS) with default Normal blend mode so
                // CoreGraphics hits AppleJPEG's direct-decode fast path (~2.8-3.0x faster
                // than stb_image; setting kCGImageByteOrder32Big disables the fast path
                // and adds ~37-52% latency on 1080p/4K JPEG).
                const ctx = CGBitmapContextCreate(
                    rgba.ptr,
                    cw,
                    ch,
                    8,
                    cw * 4,
                    cs,
                    kCGImageByteOrderDefault | kCGImageAlphaNoneSkipLast,
                ) orelse return .fallback;
                defer CGContextRelease(ctx);

                CGContextDrawImage(ctx, .{
                    .origin = .{ .x = 0.0, .y = 0.0 },
                    .size = .{ .width = @floatFromInt(cw), .height = @floatFromInt(ch) },
                }, cg_img);

                if (CGImageSourceGetStatusAtIndex(src, 0) != kCGImageStatusComplete) return .fallback;

                const rgb = allocator.alloc(u8, total_px * 3) catch return .fallback;
                packRgbaToRgb(rgb, rgba, total_px);
                return .{ .ok = .{ .rgb = rgb, .w = uw, .h = uh } };
            },
        }
    }
};

fn decodeRgbImageIO(
    allocator: std.mem.Allocator,
    encoded: []const u8,
    kind: ImageIoKind,
    expected_w: ?u32,
    expected_h: ?u32,
) ImageIoDecodeResult {
    if (comptime builtin.os.tag != .macos) return .fallback;
    return macos_imageio.decode(allocator, encoded, kind, expected_w, expected_h);
}

fn decodeRgbStb(allocator: std.mem.Allocator, encoded: []const u8) ?DecodedRgb {
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    // 4 channels so transparency composites onto white.
    const rgba = stb.stbi_load_from_memory(encoded.ptr, @intCast(encoded.len), &w, &h, &channels, 4) orelse return null;
    defer stb.stbi_image_free(rgba);
    if (w <= 0 or h <= 0) return null;
    const uw: u32 = @intCast(w);
    const uh: u32 = @intCast(h);
    if (!imageDimsWithinCap(uw, uh)) return null;
    const total_px: usize = @intCast(@as(u64, uw) * @as(u64, uh));
    const rgb = allocator.alloc(u8, total_px * 3) catch return null;
    compositeRgbaOntoWhite(rgb, rgba[0 .. total_px * 4], total_px);
    return .{ .rgb = rgb, .w = uw, .h = uh };
}

fn decodeRgbOwned(allocator: std.mem.Allocator, encoded: []const u8) ?DecodedRgb {
    // Probe dimensions and enforce edge + megapixel cap BEFORE allocating any decode buffers.
    const hdr = switch (probeImageHeader(encoded)) {
        .ok => |h| h,
        else => return null,
    };
    const px_est: u64 = @as(u64, hdr.w) * @as(u64, hdr.h);
    const working_bytes: u64 = px_est * (if (hdr.codec == .stb or hdr.can_have_alpha) @as(u64, 7) else @as(u64, 6));
    media_decode_gate.acquire(working_bytes);
    defer media_decode_gate.release(working_bytes);

    switch (hdr.codec) {
        .stb => {
            if (selectImageIoKind(encoded)) |kind| {
                switch (decodeRgbImageIO(allocator, encoded, kind, hdr.w, hdr.h)) {
                    .ok => |decoded| return decoded,
                    .too_large => return null,
                    .fallback => {},
                }
            }
            return decodeRgbStb(allocator, encoded);
        },
        .webp => {
            if (!imageDimsWithinCap(hdr.w, hdr.h)) return null;
            const total_px: usize = @intCast(@as(u64, hdr.w) * @as(u64, hdr.h));
            const rgb = allocator.alloc(u8, total_px * 3) catch return null;
            var keep_rgb = false;
            defer if (!keep_rgb) allocator.free(rgb);
            if (hdr.can_have_alpha) {
                const rgba = allocator.alloc(u8, total_px * 4) catch return null;
                defer allocator.free(rgba);
                const dims = webp.decodeRgbaInto(encoded, rgba) orelse return null;
                if (dims.width != hdr.w or dims.height != hdr.h) return null;
                compositeRgbaOntoWhite(rgb, rgba, total_px);
            } else {
                const dims = webp.decodeRgbInto(encoded, rgb) orelse return null;
                if (dims.width != hdr.w or dims.height != hdr.h) return null;
            }
            keep_rgb = true;
            return .{ .rgb = rgb, .w = hdr.w, .h = hdr.h };
        },
    }
}

fn decodeImageToPixels(allocator: std.mem.Allocator, encoded: []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.ImageData {
    // No enabled arch serves this processor: refuse before spending the decode.
    if (!arch_media.servesMode(vp.mode)) return null;
    if (archDecodeTilePayload(allocator, encoded, vp)) |tile| return tile;

    const src = decodeRgbOwned(allocator, encoded) orelse return null;
    defer src.deinit(allocator);
    const px = src.rgb.ptr;
    const src_w: u32 = src.w;
    const src_h: u32 = src.h;

    if (arch_media.decodesItself(vp)) return arch_media.decodeImage(allocator, px[0 .. @as(usize, src_h) * src_w * 3], src_h, src_w, vp);

    // Patch-grid towers: smart-resize to a multiple of patch·merge, normalize
    // (x/255−0.5)/0.5 (both processors use mean/std 0.5), then emit that
    // processor's pixel_values. `grid_h/grid_w` carry the full patch grid;
    // token count = (gh/merge)·(gw/merge). Qwen bounds the PIXEL area.
    const plan = arch_media.planImage(vp, src_w, src_h) orelse return null;
    const rh = plan.height;
    const rw = plan.width;
    const C: u32 = 3;
    const gh = rh / vp.patch;
    const gw = rw / vp.patch;
    const n: usize = @as(usize, gh) * gw;
    const feat: usize = @as(usize, C) * vp.tps * vp.patch * vp.patch;
    const plane: usize = @as(usize, rh) * rw;

    const chw = allocator.alloc(f32, @as(usize, C) * plane) catch return null;
    defer allocator.free(chw);
    const source_len: usize = @as(usize, src_h) * src_w * C;
    arch_media.normalizeChw(allocator, vp, chw, px[0..source_len], src_h, src_w, rh, rw, vp.tps) catch return null;

    const pv_bytes = allocator.alloc(u8, n * feat * 4) catch return null;
    // The final buffer is the only pixel buffer: the patch layout is written
    // straight into it, with no second 56 MB f32 copy. `alloc(u8)` promises only
    // byte alignment, so an f32 view is taken only when the pointer really is
    // 4-aligned (a shifted allocator hands back odd addresses); otherwise the
    // patches are built in an f32 scratch and copied once.
    if (std.mem.isAligned(@intFromPtr(pv_bytes.ptr), @alignOf(f32))) {
        const pv_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(pv_bytes.ptr)))[0 .. n * feat];
        vision_common.buildPixelValues(pv_f32, chw, C, rh, rw, vp.patch, vp.tps, vp.merge);
    } else {
        const pv_f32 = allocator.alloc(f32, n * feat) catch {
            allocator.free(pv_bytes);
            return null;
        };
        defer allocator.free(pv_f32);
        vision_common.buildPixelValues(pv_f32, chw, C, rh, rw, vp.patch, vp.tps, vp.merge);
        @memcpy(pv_bytes, std.mem.sliceAsBytes(pv_f32));
    }
    log.info("  Decoded {d}x{d} image → {s} grid {d}x{d} ({d} tokens, resized {d}x{d})\n", .{ src_w, src_h, @tagName(vp.mode), gh, gw, n / (@as(usize, vp.merge) * vp.merge), rw, rh });
    return .{ .pixels = pv_bytes, .width = rw, .height = rh, .grid_h = gh, .grid_w = gw };
}

const VideoDecodeOutcome = union(enum) {
    ok: struct { video: chat_mod.VideoData, output_pixels: u64, frames: usize = 0 },
    too_many_frames,
    frame_too_large,
    pixel_budget_exceeded,
    unreadable,
};

const VideoDataUrl = union(enum) {
    ok: struct { ext: [*:0]const u8, b64: []const u8 },
    err: []const u8,
};

fn parseVideoDataUrl(url: []const u8) VideoDataUrl {
    if (!std.mem.startsWith(u8, url, "data:")) {
        return .{ .err = "remote URLs are not fetched; send a base64 data URL (data:video/mp4|quicktime|x-matroska;base64,...) or a frames array" };
    }
    const sep = base64Marker(url) orelse {
        return .{ .err = "the data URL is not base64 (data:video/mp4|quicktime|x-matroska;base64,...)" };
    };
    const mime = url[0..sep];
    const ext: [*:0]const u8 = if (std.mem.eql(u8, mime, "data:video/mp4"))
        ".mp4"
    else if (std.mem.eql(u8, mime, "data:video/quicktime"))
        ".mov"
    else if (std.mem.eql(u8, mime, "data:video/x-matroska"))
        ".mkv"
    else {
        return .{ .err = "unsupported video MIME type; use video/mp4, video/quicktime, or video/x-matroska" };
    };
    const b64 = url[sep + 8 ..];
    if (!isBase64PayloadValid(b64)) {
        return .{ .err = "the base64 payload is malformed" };
    }
    return .{ .ok = .{ .ext = ext, .b64 = b64 } };
}

fn decodeVideoFrameBase64(allocator: std.mem.Allocator, url: []const u8) ?[]u8 {
    const sep = base64Marker(url) orelse return null;
    const b64 = url[sep + 8 ..];
    const decoded_size = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return null;
    const raw = allocator.alloc(u8, decoded_size) catch return null;
    std.base64.standard.Decoder.decode(raw, b64) catch {
        allocator.free(raw);
        return null;
    };
    return raw;
}

/// Normalizes `n_frames` contiguous RGB8 frames (`w x h`, `[n_frames * h * w * 3]`) into ONE
/// `chat_mod.VideoData` matching `vp`: direct contiguous CHW float32 for towers that decode
/// themselves (Step-5), or `vp.tps`-grouped merge-order patches for Qwen/GLM5.
fn normalizeRgbFramesToVideo(
    allocator: std.mem.Allocator,
    rgb_all: []const u8,
    w: u32,
    h: u32,
    n_frames: usize,
    vp: chat_mod.VisionPreproc,
    remaining_output_pixels: u64,
) VideoDecodeOutcome {
    if (!arch_media.hasVideo(vp) or n_frames == 0 or w == 0 or h == 0) return .unreadable;
    if (n_frames > MAX_VIDEO_FRAMES) return .too_many_frames;
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return .unreadable;
    if (factor == 0 or vp.tps == 0 or vp.tps > 8) return .unreadable;

    const rs = arch_media.videoResize(vp, @intCast(n_frames), h, w, factor) orelse return .unreadable;
    const rh = rs.h;
    const rw = rs.w;
    const C: u32 = 3;
    const gh = rh / vp.patch;
    const gw = rw / vp.patch;
    if (gh == 0 or gw == 0) return .unreadable;
    const n_per_group: usize = @as(usize, gh) * gw;
    const feat: usize = @as(usize, C) * vp.tps * vp.patch * vp.patch;
    const grid_t: usize = (n_frames + vp.tps - 1) / vp.tps;
    const output_pixels: u64 = @as(u64, grid_t) * @as(u64, vp.tps) * @as(u64, rh) * @as(u64, rw);
    if (output_pixels > remaining_output_pixels) return .pixel_budget_exceeded;

    const frame_rgb_len = std.math.mul(usize, std.math.mul(usize, h, w) catch return .unreadable, C) catch return .unreadable;
    if (rgb_all.len < frame_rgb_len * n_frames) return .unreadable;

    const direct_chw = arch_media.decodesItself(vp);
    if (direct_chw and vp.tps != 1) return .unreadable;

    const chw_len: usize = @as(usize, C) * rh * rw;
    const total_floats = if (direct_chw)
        std.math.mul(usize, grid_t, chw_len) catch return .pixel_budget_exceeded
    else
        std.math.mul(usize, grid_t, std.math.mul(usize, n_per_group, feat) catch return .pixel_budget_exceeded) catch return .pixel_budget_exceeded;
    const total_bytes = std.math.mul(usize, total_floats, 4) catch return .pixel_budget_exceeded;
    const pv_bytes = allocator.alloc(u8, total_bytes) catch return .unreadable;
    var ok = false;
    defer if (!ok) allocator.free(pv_bytes);

    if (direct_chw) {
        const frame_f32 = allocator.alloc(f32, chw_len) catch return .unreadable;
        defer allocator.free(frame_f32);
        const frame_bytes = chw_len * 4;
        for (0..grid_t) |g| {
            const src = rgb_all[g * frame_rgb_len ..][0..frame_rgb_len];
            arch_media.normalizeChw(allocator, vp, frame_f32, src, h, w, rh, rw, @intCast(n_frames)) catch return .unreadable;
            @memcpy(pv_bytes[g * frame_bytes ..][0..frame_bytes], std.mem.sliceAsBytes(frame_f32));
        }
    } else {
        var group_bufs: [8]?[]f32 = @splat(null);
        defer for (&group_bufs) |*slot| if (slot.*) |buf| allocator.free(buf);
        for (0..vp.tps) |k| {
            group_bufs[k] = allocator.alloc(f32, chw_len) catch return .unreadable;
        }
        const group_floats = n_per_group * feat;
        const group_out = allocator.alloc(f32, group_floats) catch return .unreadable;
        defer allocator.free(group_out);
        const group_bytes = group_floats * 4;
        var group_frames: [8][]const f32 = undefined;
        for (0..grid_t) |g| {
            for (0..vp.tps) |k| {
                const frame_idx = g * vp.tps + k;
                if (frame_idx < n_frames) {
                    const src = rgb_all[frame_idx * frame_rgb_len ..][0..frame_rgb_len];
                    const dst = group_bufs[k].?;
                    arch_media.normalizeChw(allocator, vp, dst, src, h, w, rh, rw, @intCast(n_frames)) catch return .unreadable;
                    group_frames[k] = dst;
                } else {
                    group_frames[k] = group_frames[k - 1];
                }
            }
            vision_common.buildPixelValuesVideo(group_out, group_frames[0..vp.tps], C, rh, rw, vp.patch, vp.merge);
            @memcpy(pv_bytes[g * group_bytes ..][0..group_bytes], std.mem.sliceAsBytes(group_out));
        }
    }

    ok = true;
    return .{ .ok = .{
        .video = .{ .pixels = pv_bytes, .grid_t = @intCast(grid_t), .grid_h = gh, .grid_w = gw },
        .output_pixels = output_pixels,
        .frames = n_frames,
    } };
}

/// Decodes an inline container video (`data:video/mp4|quicktime|x-matroska;base64,...`) into ONE
/// `chat_mod.VideoData` by extracting evenly-spaced RGB8 frames via Apple AVFoundation.
fn decodeVideoContainerChecked(
    allocator: std.mem.Allocator,
    container_bytes: []const u8,
    ext: [*:0]const u8,
    explicit_fps: ?f64,
    max_frames: u32,
    vp: chat_mod.VisionPreproc,
    remaining_output_pixels: u64,
) VideoDecodeOutcome {
    if (!arch_media.hasVideo(vp) or container_bytes.len == 0 or max_frames == 0) return .unreadable;
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return .unreadable;
    if (factor == 0 or vp.tps == 0 or vp.tps > 8) return .unreadable;

    // Bound extraction frame count and AVFoundation decode size up front for fixed-size towers (Step-5).
    var effective_max_frames: u32 = max_frames;
    var max_target_side: u32 = 0;
    if (arch_media.decodesItself(vp)) {
        const probe = arch_media.videoResize(vp, 1, 1, 1, factor) orelse return .unreadable;
        const per_frame_px = @as(u64, probe.h) * @as(u64, probe.w);
        if (per_frame_px == 0) return .unreadable;
        const budget_frames = remaining_output_pixels / per_frame_px;
        if (budget_frames == 0) return .pixel_budget_exceeded;
        effective_max_frames = @intCast(@min(@as(u64, effective_max_frames), budget_frames));
        max_target_side = @max(probe.h, probe.w);
    }

    const started = monotonicNs();
    defer media_decode_ns += monotonicNs() - started;

    // Gate concurrent transient video decode working sets against `H-01` using a decoded working-set floor
    // so small highly-compressed H.264/HEVC streams cannot bypass `MAX_CONCURRENT_DECODE_BYTES`.
    const gate_bytes = videoContainerGateBytes(container_bytes.len);
    media_decode_gate.acquire(gate_bytes);
    defer media_decode_gate.release(gate_bytes);

    var extracted: SushiVideoFrames = .{};
    const rc = sushi_extract_video_frames(
        container_bytes.ptr,
        container_bytes.len,
        ext,
        explicit_fps orelse 0.0,
        effective_max_frames,
        DEFAULT_VIDEO_CONTAINER_MAX_FRAMES,
        max_target_side,
        MAX_IMAGE_EDGE,
        MAX_IMAGE_PIXELS,
        videoContainerMaxTotalPixels(gate_bytes),
        gate_bytes,
        VIDEO_EXTRACT_DEADLINE_MS,
        &extracted,
    );
    defer sushi_free_video_frames(&extracted);

    if (rc != SUSHI_VIDEO_OK) {
        return switch (rc) {
            SUSHI_VIDEO_ERR_TOO_MANY_FRAMES => .too_many_frames,
            SUSHI_VIDEO_ERR_FRAME_TOO_LARGE => .frame_too_large,
            SUSHI_VIDEO_ERR_PIXEL_BUDGET => .pixel_budget_exceeded,
            else => .unreadable,
        };
    }
    const rgb_ptr = extracted.rgb orelse return .unreadable;
    if (extracted.count == 0 or extracted.width == 0 or extracted.height == 0) return .unreadable;
    const total_rgb = std.math.mul(usize, std.math.mul(usize, extracted.count, extracted.width) catch return .unreadable, std.math.mul(usize, extracted.height, 3) catch return .unreadable) catch return .unreadable;
    var out = normalizeRgbFramesToVideo(allocator, rgb_ptr[0..total_rgb], extracted.width, extracted.height, extracted.count, vp, remaining_output_pixels);
    switch (out) {
        .ok => |*res| {
            res.video.fps = if (explicit_fps) |f|
                f
            else if (extracted.duration_sec > 0.0)
                @as(f64, @floatFromInt(extracted.count)) / extracted.duration_sec
            else
                1.0;
        },
        else => {},
    }
    return out;
}

/// Decode a `video_url` block's `frames` array — already-decoded-by-the-client
/// JPEG/PNG data URLs, one per sampled frame; no video codec exists anywhere in
/// this codebase, so frame extraction is the client's job — into ONE
/// `chat_mod.VideoData`. All frames share ONE smart-resize target, computed
/// from the FIRST frame and applied to every frame (a video's whole patch grid
/// must be identical across frames), then grouped into `vp.tps`-sized temporal-
/// patch groups — the last group pads by repeating its final frame, matching
/// HF's video processor.
///
/// Header-probes every frame and checks frame count + total source & output
/// pixel budgets BEFORE decoding any pixels, then decodes and normalizes one
/// temporal group at a time so peak host RAM never holds all decoded RGB frames
/// simultaneously.
/// One video frame's still-encoded bytes, borrowed from the header pass's cache
/// when it holds the frame and decoded here otherwise.
const VideoFrameBytes = struct {
    bytes: []const u8,
    owned: ?[]u8 = null,

    fn deinit(self: *const VideoFrameBytes, allocator: std.mem.Allocator) void {
        if (self.owned) |raw| allocator.free(raw);
    }
};

fn videoFrameBytes(allocator: std.mem.Allocator, cache: []const []u8, urls: []const []const u8, idx: usize) ?VideoFrameBytes {
    // A cache that holds every frame holds them in frame order, so `cache[idx]`
    // IS frame `idx`. A partial cache is never read: it has no per-frame indices.
    if (cache.len == urls.len) return .{ .bytes = cache[idx] };
    const raw = decodeVideoFrameBase64(allocator, urls[idx]) orelse return null;
    return .{ .bytes = raw, .owned = raw };
}

fn decodeVideoUrlContentChecked(
    allocator: std.mem.Allocator,
    frame_urls: []const []const u8,
    vp: chat_mod.VisionPreproc,
    remaining_output_pixels: u64,
) VideoDecodeOutcome {
    if (!arch_media.hasVideo(vp) or frame_urls.len == 0) return .unreadable;
    if (frame_urls.len > MAX_VIDEO_FRAMES) return .too_many_frames;
    const factor = std.math.mul(u32, vp.patch, vp.merge) catch return .unreadable;
    if (factor == 0 or vp.tps == 0 or vp.tps > 8) return .unreadable;

    // Pass 1: probe every frame header and enforce per-frame and cumulative
    // source pixel budgets BEFORE decoding any pixel buffer. Each frame is
    // base64-decoded ONCE here and, while the cache budget allows, the decoded
    // (still encoded-image) bytes are held for pass 2, which used to decode every
    // frame a second time.
    var decoded_frames = std.ArrayList([]u8).empty;
    var cached_bytes: u64 = 0;
    var cache_frames = true;
    defer {
        for (decoded_frames.items) |raw| allocator.free(raw);
        decoded_frames.deinit(allocator);
    }
    var first_w: u32 = 0;
    var first_h: u32 = 0;
    var total_src_pixels: u64 = 0;
    for (frame_urls, 0..) |url, idx| {
        const raw = decodeVideoFrameBase64(allocator, url) orelse return .unreadable;
        // Hold the frame for the pixel pass while the cache stays inside its
        // budget; past it the cache is dropped and frames are decoded per group
        // again, so peak memory never grows with the frame count.
        var raw_owned = true;
        if (cache_frames and cached_bytes + raw.len <= MAX_VIDEO_FRAME_CACHE_BYTES) {
            decoded_frames.append(allocator, raw) catch {
                allocator.free(raw);
                return .unreadable;
            };
            cached_bytes += raw.len;
            raw_owned = false;
        } else if (cache_frames) {
            // The frame set is past the cache budget: drop what was held and stop
            // caching, so pass 2 decodes each frame it needs instead of reading a
            // cache whose slots no longer line up with frame indices.
            for (decoded_frames.items) |held| allocator.free(held);
            decoded_frames.clearRetainingCapacity();
            cached_bytes = 0;
            cache_frames = false;
        }
        defer if (raw_owned) allocator.free(raw);
        const hdr = switch (probeImageHeader(raw)) {
            .ok => |h| h,
            .too_large => return .frame_too_large,
            .unreadable => return .unreadable,
        };
        total_src_pixels +|= @as(u64, hdr.w) * @as(u64, hdr.h);
        if (total_src_pixels > MAX_VIDEO_SOURCE_PIXELS) return .pixel_budget_exceeded;
        if (idx == 0) {
            first_w = hdr.w;
            first_h = hdr.h;
        }
    }

    const rs = arch_media.videoResize(vp, @intCast(frame_urls.len), first_h, first_w, factor) orelse return .unreadable;
    const rh = rs.h;
    const rw = rs.w;
    const C: u32 = 3;
    const gh = rh / vp.patch;
    const gw = rw / vp.patch;
    if (gh == 0 or gw == 0) return .unreadable;
    const n_per_group: usize = @as(usize, gh) * gw;
    const feat: usize = @as(usize, C) * vp.tps * vp.patch * vp.patch;
    const grid_t: usize = (frame_urls.len + vp.tps - 1) / vp.tps;
    const output_pixels: u64 = @as(u64, grid_t) * @as(u64, vp.tps) * @as(u64, rh) * @as(u64, rw);
    if (output_pixels > remaining_output_pixels) return .pixel_budget_exceeded;

    // Pass 2: decode and normalize one temporal group (`<= vp.tps` frames) at a time,
    // freeing each frame's RGB immediately after resize.
    const direct_chw = arch_media.decodesItself(vp);
    if (direct_chw and vp.tps != 1) return .unreadable;
    const chw_len: usize = @as(usize, C) * rh * rw;
    const total_floats = if (direct_chw)
        std.math.mul(usize, grid_t, chw_len) catch return .pixel_budget_exceeded
    else
        std.math.mul(usize, grid_t, std.math.mul(usize, n_per_group, feat) catch return .pixel_budget_exceeded) catch return .pixel_budget_exceeded;
    const total_bytes = std.math.mul(usize, total_floats, 4) catch return .pixel_budget_exceeded;
    const pv_bytes = allocator.alloc(u8, total_bytes) catch return .unreadable;
    var ok = false;
    defer if (!ok) allocator.free(pv_bytes);

    if (direct_chw) {
        const frame_f32 = allocator.alloc(f32, chw_len) catch return .unreadable;
        defer allocator.free(frame_f32);
        const frame_bytes = chw_len * 4;
        for (0..grid_t) |g| {
            const fb = videoFrameBytes(allocator, decoded_frames.items, frame_urls, g) orelse return .unreadable;
            defer fb.deinit(allocator);
            const rgb = decodeRgbOwned(allocator, fb.bytes) orelse return .unreadable;
            defer rgb.deinit(allocator);
            const source_len: usize = @as(usize, rgb.h) * rgb.w * C;
            arch_media.normalizeChw(allocator, vp, frame_f32, rgb.rgb[0..source_len], rgb.h, rgb.w, rh, rw, @intCast(frame_urls.len)) catch return .unreadable;
            @memcpy(pv_bytes[g * frame_bytes ..][0..frame_bytes], std.mem.sliceAsBytes(frame_f32));
        }
    } else {
        var group_bufs: [8]?[]f32 = @splat(null);
        defer for (&group_bufs) |*slot| if (slot.*) |buf| allocator.free(buf);
        for (0..vp.tps) |k| {
            group_bufs[k] = allocator.alloc(f32, chw_len) catch return .unreadable;
        }
        const group_floats = n_per_group * feat;
        const group_out = allocator.alloc(f32, group_floats) catch return .unreadable;
        defer allocator.free(group_out);
        const group_bytes = group_floats * 4;

        var group_frames: [8][]const f32 = undefined;
        var g: usize = 0;
        while (g < grid_t) : (g += 1) {
            var k: usize = 0;
            while (k < vp.tps) : (k += 1) {
                const frame_idx = g * vp.tps + k;
                if (frame_idx < frame_urls.len) {
                    const fb = videoFrameBytes(allocator, decoded_frames.items, frame_urls, frame_idx) orelse return .unreadable;
                    defer fb.deinit(allocator);
                    const rgb = decodeRgbOwned(allocator, fb.bytes) orelse return .unreadable;
                    defer rgb.deinit(allocator);
                    const source_len: usize = @as(usize, rgb.h) * rgb.w * C;
                    const dst = group_bufs[k].?;
                    arch_media.normalizeChw(allocator, vp, dst, rgb.rgb[0..source_len], rgb.h, rgb.w, rh, rw, @intCast(frame_urls.len)) catch return .unreadable;
                    group_frames[k] = dst;
                } else {
                    // Tail group pads by repeating its final frame.
                    group_frames[k] = group_frames[k - 1];
                }
            }
            vision_common.buildPixelValuesVideo(group_out, group_frames[0..vp.tps], C, rh, rw, vp.patch, vp.merge);
            @memcpy(pv_bytes[g * group_bytes ..][0..group_bytes], std.mem.sliceAsBytes(group_out));
        }
    }

    log.info("  Decoded {d} frames → {s} video grid_t={d} grid {d}x{d} ({d} tokens, resized {d}x{d})\n", .{
        frame_urls.len, @tagName(vp.mode), grid_t, gh, gw, grid_t * n_per_group / (@as(usize, vp.merge) * vp.merge), rw, rh,
    });
    ok = true;
    return .{ .ok = .{
        .video = .{ .pixels = pv_bytes, .grid_t = @intCast(grid_t), .grid_h = gh, .grid_w = gw },
        .output_pixels = output_pixels,
        .frames = frame_urls.len,
    } };
}

fn decodeVideoUrlContent(allocator: std.mem.Allocator, frame_urls: []const []const u8, vp: chat_mod.VisionPreproc) ?chat_mod.VideoData {
    return switch (decodeVideoUrlContentChecked(allocator, frame_urls, vp, MAX_VIDEO_OUTPUT_PIXELS)) {
        .ok => |res| res.video,
        else => null,
    };
}

/// Decode a `video_url` block's `frames` array into `list`, mirroring
/// `appendImageUrlContent`'s append-or-report shape.
pub fn appendVideoUrlContent(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(chat_mod.VideoData),
    frame_urls: []const []const u8,
    vp: chat_mod.VisionPreproc,
) bool {
    const vid = decodeVideoUrlContent(allocator, frame_urls, vp) orelse return false;
    list.append(allocator, vid) catch {
        allocator.free(vid.pixels);
        return false;
    };
    return true;
}

test "RequestMedia frees every decoded buffer it was handed" {
    // std.testing.allocator fails this test on a leak, which is the whole
    // point: the owner is the only thing that frees `pixels`/`samples`, so a
    // gutted `deinit` is caught here rather than in a week of RSS growth.
    const a = std.testing.allocator;
    var media = RequestMedia.init(a);

    const img_slot = try media.openImages();
    try media.images(img_slot).append(a, .{
        .pixels = try a.alloc(u8, 4096),
        .width = 32,
        .height = 32,
    });
    try media.images(img_slot).append(a, .{
        .pixels = try a.alloc(u8, 2048),
        .width = 16,
        .height = 32,
    });

    const vid_slot = try media.openVideos();
    try media.videos(vid_slot).append(a, .{
        .pixels = try a.alloc(u8, 1024),
        .grid_t = 1,
        .grid_h = 2,
        .grid_w = 2,
    });

    const aud_slot = try media.openAudio();
    try media.audio(aud_slot).append(a, .{ .samples = try a.alloc(u8, 512) });

    // A borrowed slice for `Message.images`; empty slots read back as null so a
    // message with no media keeps a null field rather than an empty slice.
    try std.testing.expectEqual(@as(usize, 2), (media.imagesSlice(img_slot) orelse return error.NoImages).len);
    try std.testing.expectEqual(@as(usize, 1), (media.videosSlice(vid_slot) orelse return error.NoVideos).len);
    try std.testing.expectEqual(@as(usize, 1), (media.audioSlice(aud_slot) orelse return error.NoAudio).len);
    const empty = try media.openImages();
    try std.testing.expect(media.imagesSlice(empty) == null);

    media.deinit();
}

test "readOpenAiMessages: every message's media decodes and sits at its content offset" {
    // An agent turn: the human's screenshot two turns back, then a tool result
    // carrying a new one. Both reach the prompt, each where it was sent.
    var t = try testOpenAiWire("{\"messages\":[" ++
        "{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," ++ test_png_red ++ "\"}},{\"type\":\"text\",\"text\":\"look\"}]}," ++
        "{\"role\":\"assistant\",\"content\":\"seen\"}," ++
        "{\"role\":\"user\",\"content\":\"take a screenshot\"}," ++
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"screenshot\",\"arguments\":\"{}\"}}]}," ++
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":[{\"type\":\"text\",\"text\":\"shot:\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," ++ test_png_blue ++ "\"}}]}" ++
        "]}");
    defer t.parsed.deinit();
    defer t.wire.deinit();
    try std.testing.expect(t.wire.media.refusal() == null);
    const msgs = t.wire.messages.items;
    try std.testing.expectEqual(@as(usize, 5), msgs.len);
    try std.testing.expectEqualStrings("look", msgs[0].content);
    try std.testing.expectEqual(@as(usize, 1), msgs[0].images.?.len);
    try std.testing.expectEqualSlices(chat_mod.MediaPart, &.{.{ .at = 0, .kind = .image }}, msgs[0].media_parts.?);
    try std.testing.expectEqualStrings("tool", msgs[4].role);
    try std.testing.expectEqualStrings("shot:", msgs[4].content);
    try std.testing.expectEqual(@as(usize, 1), msgs[4].images.?.len);
    try std.testing.expectEqualSlices(chat_mod.MediaPart, &.{.{ .at = 5, .kind = .image }}, msgs[4].media_parts.?);
    try std.testing.expect(!std.mem.eql(u8, msgs[0].images.?[0].pixels, msgs[4].images.?[0].pixels));

    var flat = try flattenMedia(std.testing.allocator, msgs);
    defer flat.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 2), flat.images.len);
    try std.testing.expectEqual(msgs[0].images.?[0].pixels.ptr, flat.images[0].pixels.ptr);
}

test "an input_audio part sent to a vision-only model is refused by name" {
    // In the walk, where the part is named...
    var t = try testOpenAiWire("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"listen\"},{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"AAAAAA==\",\"format\":\"wav\"}}]}]}");
    defer t.parsed.deinit();
    defer t.wire.deinit();
    try std.testing.expectEqualStrings("messages[1]: input_audio is not supported by this model", t.wire.media.refusal().?.text());
    // ...and at placement, for decoded audio a vision tower cannot encode.
    const audio = [_]chat_mod.AudioData{.{ .samples = "\x00\x00\x00\x00" }};
    const msgs = [_]chat_mod.Message{.{ .role = "user", .content = "listen", .audio = &audio }};
    var flat = try flattenMedia(std.testing.allocator, &msgs);
    defer flat.deinit(std.testing.allocator);
    const fault = mediaKindRefusal(&msgs, flat, true, false) orelse return error.TestExpectedRefusal;
    try std.testing.expect(std.mem.startsWith(u8, fault.text(), "input_audio is not supported by this model"));
    try std.testing.expect(std.mem.indexOf(u8, mediaKindRefusal(&msgs, flat, false, false).?.text(), "audio") != null);
}

test "the largest-image encode bill covers any single image the tower's processor admits" {
    const t = std.testing;
    const sides = [_][2]u32{ .{ 1080, 1920 }, .{ 20000, 20000 }, .{ 30000, 64 }, .{ 64, 30000 }, .{ 4321, 3210 }, .{ 7, 9 } };
    for (fx.towerConfigs()) |row| {
        const config = row orelse continue;
        const reserve = arch_media.largestImageEncodeBytes(&config);
        const vp = visionPreprocFromConfig(&config);
        var largest: u64 = 0;
        for (sides) |s| {
            const plan = arch_media.planImage(vp, s[1], s[0]).?;
            const img = [_]chat_mod.ImageData{testGridImage(plan.grid_h, plan.grid_w, "")};
            const bill = visionEncodeBill(&config, &img, &.{}, arch_media.imageRows(&config, vp.merge, img[0].grid_h, img[0].grid_w)).bytes;
            try t.expect(bill <= reserve);
            largest = @max(largest, bill);
        }
        try t.expect(largest * 10 >= reserve * 9);
    }
}

test "the largest-image reserve covers the rows the runtime bills of any image Hy4 and DeepSeek admit" {
    var hy4 = try model_parse.parseConfigText(std.Io.Threaded.global_single_threaded.io(), std.testing.allocator, "", @import("hy4flash/hy4_config.zig").release_config);
    defer hy4.deinit(std.testing.allocator);
    const dsv_full = arch_media.testConfig("deepseek_v41");
    const dsv: ?model_mod.ModelConfig = if (dsv_full) |f| .{ .model_type = "deepseek_v41", .dsv41 = f.dsv41 } else null;
    const step5 = arch_media.testConfig("step5_vl");
    // The tall and wide extremes put the most newline rows beside the fewest cells.
    const sides = [_][2]u32{ .{ 73728, 32 }, .{ 32, 73728 }, .{ 20000, 20000 }, .{ 4321, 3210 }, .{ 30000, 64 }, .{ 64, 30000 } };
    for ([_]?model_mod.ModelConfig{ hy4, dsv, step5 }) |row| {
        const config = row orelse continue;
        const reserve = arch_media.largestImageEncodeBytes(&config);
        const vp = visionPreprocFromConfig(&config);
        for (sides) |s| {
            const plan = arch_media.planImage(vp, s[1], s[0]) orelse continue;
            const img = [_]chat_mod.ImageData{testGridImage(plan.grid_h, plan.grid_w, "")};
            const rows = arch_media.imageRows(&config, vp.merge, plan.grid_h, plan.grid_w);
            try std.testing.expect(visionEncodeBill(&config, &img, &.{}, rows).bytes <= reserve);
        }
    }
}

test "an image request bills its encode the same on a streamed load as on a resident one" {
    const t = std.testing;
    const img = [_]chat_mod.ImageData{testGridImage(46, 82, "")};
    for (fx.towerConfigs()) |row| {
        const resident = row orelse continue;
        var streamed = resident;
        streamed.expert_streaming = true;
        streamed.expert_vision_tower_bytes = 1 << 30;
        streamed.expert_vision_encode_bytes = arch_media.largestImageEncodeBytes(&resident);
        const bill = visionEncodeBill(&resident, &img, &.{}, 943);
        try t.expectEqual(bill.bytes, visionEncodeBill(&streamed, &img, &.{}, 943).bytes);
        try t.expect(towerFitFault(&streamed, &img, &.{}, 943, bill.bytes) == null);
        try t.expect(towerFitFault(&streamed, &img, &.{}, 943, bill.bytes - 1) != null);
    }
}

test "towerFitFault admits an image at the 1536^2 cap when 9 GB is free" {
    var config = model_mod.ModelConfig{};
    config.qv_heads = 16;
    config.qv_hidden = 1152;
    config.qv_intermediate = 4304;
    config.qv_out_hidden = 2560;
    // Measured per-block peak at 96x96 patches: 6.1 GB (`qwen vision ubench`).
    const cap = [_]chat_mod.ImageData{testGridImage(96, 96, "")};
    try std.testing.expect(towerFitFault(&config, &cap, &.{}, 2304, 9_000_000_000) == null);
}

test "towerFitFault bills a MiMo image by the MiMo-ViT's measured scratch, not score sheets" {
    var config = model_mod.ModelConfig{};
    config.mimo_vision = true;
    if (!arch_media.claimed(&config)) return;
    config.qv_heads = 32;
    config.mvit_kv_heads = 8;
    config.qv_head_dim = 64;
    config.qv_hidden = 1280;
    config.qv_intermediate = 4608;
    config.qv_out_hidden = 4096;
    // The engine's 1536^2 cap: 96x96 patches. N^2 score sheets would bill ~33 GB.
    const cap = [_]chat_mod.ImageData{testGridImage(96, 96, "")};
    const need = arch_media.scratchBytes(&config, 9216);
    try std.testing.expect(need < 3 * (1 << 30));
    try std.testing.expect(towerFitFault(&config, &cap, &.{}, 2304, 3 * (1 << 30)) == null);
    try std.testing.expect(towerFitFault(&config, &cap, &.{}, 2304, need / 2) != null);
}

test "towerFitFault refuses an encode whose scratch does not fit, naming both sizes" {
    var config = model_mod.ModelConfig{ .qwen_vision = true };
    if (!arch_media.claimed(&config)) return;
    config.qv_heads = 16;
    config.qv_hidden = 1152;
    config.qv_intermediate = 4304;
    config.qv_out_hidden = 2560;
    // ~8100 patches is a 1920x1080 screenshot at the 1536^2 cap: one block's f32 score sheet is 4.2 GB.
    const shot = [_]chat_mod.ImageData{ testGridImage(90, 90, ""), testGridImage(8, 8, "") };
    const need = arch_media.scratchBytes(&config, 8100);
    try std.testing.expect(need > 4 * (1 << 30));
    const fault = towerFitFault(&config, &shot, &.{}, 2041, need / 2) orelse return error.TestExpectedRefusal;
    errdefer std.debug.print("{s}\n", .{fault.text()});
    try std.testing.expect(std.mem.startsWith(u8, fault.text(), "This image or video needs "));
    try std.testing.expect(std.mem.indexOf(u8, fault.text(), "\n- Send a smaller image or a shorter video") != null);
    try std.testing.expect(std.mem.indexOf(u8, fault.text(), "\n- Quit other apps or unload another model") != null);
    try std.testing.expect(!fault.server_error);
    try std.testing.expect(towerFitFault(&config, &shot, &.{}, 2041, need * 2) == null);
    // A tower this check does not model is not refused by it.
    config.qv_heads = 0;
    try std.testing.expect(towerFitFault(&config, &shot, &.{}, 2041, 0) == null);
}

test "tokenize cache keyFor: a media part's position keys the render, its pixels do not" {
    // The template renders a placeholder per part; the pixels never reach
    // the rendered text, so two screenshots at the same spot share a prompt.
    const a = [_]chat_mod.ImageData{.{ .pixels = "a", .width = 8, .height = 8 }};
    const b = [_]chat_mod.ImageData{.{ .pixels = "b", .width = 8, .height = 8 }};
    const lead = [_]chat_mod.MediaPart{.{ .at = 0, .kind = .image }};
    const tail = [_]chat_mod.MediaPart{.{ .at = 15, .kind = .image }};
    const with_a = [_]chat_mod.Message{.{ .role = "user", .content = "what's in this?", .images = &a, .media_parts = &lead }};
    const with_b = [_]chat_mod.Message{.{ .role = "user", .content = "what's in this?", .images = &b, .media_parts = &lead }};
    const moved = [_]chat_mod.Message{.{ .role = "user", .content = "what's in this?", .images = &a, .media_parts = &tail }};
    const text = [_]chat_mod.Message{.{ .role = "user", .content = "what's in this?" }};
    const k_a = (try tokenize_cache_mod.testKey(&with_a, null, null, false, null, false, null));
    try std.testing.expectEqual(k_a, (try tokenize_cache_mod.testKey(&with_b, null, null, false, null, false, null)));
    try std.testing.expect(k_a != (try tokenize_cache_mod.testKey(&moved, null, null, false, null, false, null)));
    try std.testing.expect(k_a != (try tokenize_cache_mod.testKey(&text, null, null, false, null, false, null)));
}

fn testGridImage(grid_h: u32, grid_w: u32, pixels: []const u8) chat_mod.ImageData {
    return .{ .pixels = pixels, .width = grid_w * 16, .height = grid_h * 16, .grid_h = grid_h, .grid_w = grid_w };
}

test "placeMedia expands each placeholder to its block's rows, in prompt order" {
    var config = model_mod.ModelConfig{};
    config.qwen_vision = true;
    config.qv_merge = 2;
    config.image_token_id = 9;
    config.video_token_id = 8;
    // <vs> image <ve> text <vs> video <ve> text <vs> image <ve>
    const ids = [_]u32{ 1, 7, 9, 6, 2, 7, 8, 6, 3, 7, 9, 6 };
    const images = [_]chat_mod.ImageData{ testGridImage(4, 4, "a"), testGridImage(2, 6, "b") };
    const videos = [_]chat_mod.VideoData{.{ .pixels = "v", .grid_t = 2, .grid_h = 2, .grid_w = 2 }};
    const found = countMediaPlaceholders(&ids, &config);
    try std.testing.expectEqual(@as(usize, 2), found.images);
    try std.testing.expectEqual(@as(usize, 1), found.videos);
    var placed = try placeMedia(std.testing.allocator, &ids, &config, &images, &videos, &.{}, null);
    defer placed.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u32, &.{ 1, 7, 9, 9, 9, 9, 6, 2, 7, 8, 8, 6, 3, 7, 9, 9, 9, 6 }, placed.ids);
    try std.testing.expectEqual(@as(usize, 9), placed.rows);
    try std.testing.expectEqualSlices(PlacedMedia, &.{
        .{ .kind = .image, .start = 2, .rows = 4, .token_len = 4 },
        .{ .kind = .video, .start = 9, .rows = 2, .token_len = 2 },
        .{ .kind = .image, .start = 14, .rows = 3, .token_len = 3 },
    }, placed.items);
}

test "a media request whose prompt holds a placeholder id its media did not put there is refused by name, never spliced" {
    var cfg = model_mod.ModelConfig{};
    cfg.qwen_vision = true;
    cfg.qv_merge = 2;
    cfg.image_token_id = 9;
    cfg.video_token_id = 8;
    var entry = model_registry_mod.LoadedModel{
        .allocator = std.testing.allocator,
        .id = "m",
        .path = "",
        .bytes_on_disk = 0,
        .arch_hint = .static(""),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        // Only its presence is read: placement refuses before any encode.
        .vision_encoder = @ptrFromInt(0x1000),
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    const images = [_]chat_mod.ImageData{testGridImage(4, 4, "a")};
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "what is this", .images = &images }};
    // The template's placeholder for the image, and a stray one: an image id spelled in the user's text, an earlier
    // turn's reply re-tokenized, or a video id where no video was sent.
    const cases = [_][]const u32{
        &.{ 1, 7, 9, 6, 2, 9, 3 },
        &.{ 1, 9, 4, 7, 9, 6, 2 },
        &.{ 1, 7, 9, 6, 2, 8, 3 },
    };
    for (cases) |ids| {
        var flat = try flattenMedia(std.testing.allocator, &messages);
        defer flat.deinit(std.testing.allocator);
        switch (try placeRequestMedia(std.testing.allocator, &entry, &messages, flat, ids)) {
            .placed => |p| {
                var placed = p;
                placed.deinit(std.testing.allocator);
                return error.StrayPlaceholderPlaced;
            },
            .refused => |fault| {
                try std.testing.expectEqual(@as(u16, 400), fault.code());
                try std.testing.expect(std.mem.indexOf(u8, fault.text(), "placeholders for 1 images and 0 videos") != null);
            },
        }
    }
}

test "deepseek_v41: the image token spelled in a text-only prompt is text, with no placeholder check" {
    // The released tokenizer splits `<｜deepseek_image｜>` out of any text (an AGENTS.md that names it);
    // only attached media make an id a placeholder, and this arch serves none.
    var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
    cfg.image_token_id = 129264;
    var entry = model_registry_mod.LoadedModel{
        .allocator = std.testing.allocator,
        .id = "m",
        .path = "",
        .bytes_on_disk = 0,
        .arch_hint = .static("deepseek_v41"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = null,
        .chat_config = null,
        .vision_encoder = null,
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = "the token <｜deepseek_image｜> is reserved" }};
    var ids = try std.testing.allocator.dupe(u32, &.{ 0, 128803, 5, 129264, 6, 128804 });
    defer std.testing.allocator.free(ids);
    const before = ids;
    switch (try prepareRequestMedia(std.testing.allocator, &entry, &messages, &ids, 1 << 20)) {
        .ready => |ready| {
            var r = ready;
            defer r.deinit(std.testing.allocator);
        },
        .refused => return error.TextOnlyPromptRefused,
    }
    try std.testing.expectEqualSlices(u32, &.{ 0, 128803, 5, 129264, 6, 128804 }, ids);
    try std.testing.expectEqual(before.ptr, ids.ptr);
    const found = countMediaPlaceholders(ids, &cfg);
    try std.testing.expectEqual(@as(usize, 1), found.images);
}

test "mediaChain keys every block by its content and the blocks before it (invariant to start)" {
    const a = testGridImage(2, 2, "pixels-a");
    const b = testGridImage(2, 2, "pixels-b");
    const chainOf = struct {
        fn f(placed: []const PlacedMedia, images: []const chat_mod.ImageData) ![]prefix_cache_mod.MediaSpan {
            return mediaChain(std.testing.allocator, placed, images, &.{}, null);
        }
    }.f;
    const one = try chainOf(&.{.{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }}, &.{a});
    defer std.testing.allocator.free(one);
    const two = try chainOf(&.{ .{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }, .{ .kind = .image, .start = 10, .rows = 1, .token_len = 1 } }, &.{ a, b });
    defer std.testing.allocator.free(two);
    const moved = try chainOf(&.{.{ .kind = .image, .start = 4, .rows = 1, .token_len = 1 }}, &.{a});
    defer std.testing.allocator.free(moved);
    const other = try chainOf(&.{.{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }}, &.{b});
    defer std.testing.allocator.free(other);
    const swapped = try chainOf(&.{ .{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }, .{ .kind = .image, .start = 10, .rows = 1, .token_len = 1 } }, &.{ b, a });
    defer std.testing.allocator.free(swapped);

    // Appending a block keeps the earlier keys: the prefix cache matches on them.
    try std.testing.expectEqual(one[0], two[0]);
    try std.testing.expectEqual(@as(usize, 10), two[1].start);
    try std.testing.expectEqual(@as(usize, 1), two[1].len);
    try std.testing.expect(two[1].key != one[0].key);
    // Moving `start` updates `span.start` while keeping `span.key` tokenization-invariant.
    try std.testing.expectEqual(@as(usize, 4), moved[0].start);
    try std.testing.expectEqual(@as(usize, 1), moved[0].len);
    try std.testing.expectEqual(one[0].key, moved[0].key);
    try std.testing.expect(other[0].key != one[0].key);
    try std.testing.expect(swapped[1].key != two[1].key);
    for ([_][]const prefix_cache_mod.MediaSpan{ one, two, moved, other, swapped }) |chain| {
        for (chain) |span| {
            try std.testing.expectEqual(@as(usize, 1), span.len);
            try std.testing.expect(span.key != 0);
        }
    }
}

test "mediaChain keys the same pixels apart under a bf16 tower and the requantized one" {
    const saved = vision_common.vision_bf16;
    defer vision_common.vision_bf16 = saved;
    const img = testGridImage(2, 2, "pixels-a");
    const placed = [_]PlacedMedia{.{ .kind = .image, .start = 3, .rows = 1, .token_len = 1 }};
    var keys: [2][2]u64 = undefined;
    for ([_]bool{ false, true }, &keys) |bf16, *pair| {
        vision_common.vision_bf16 = bf16;
        for (pair) |*k| {
            const chain = try mediaChain(std.testing.allocator, &placed, &.{img}, &.{}, null);
            defer std.testing.allocator.free(chain);
            k.* = chain[0].key;
        }
    }
    try std.testing.expectEqual(keys[0][0], keys[0][1]);
    try std.testing.expectEqual(keys[1][0], keys[1][1]);
    try std.testing.expect(keys[0][0] != keys[1][0]);
}

test "parseAudioContent decodes base64 float32 PCM and rejects bad lengths" {
    // 2 float32 samples = 8 bytes. base64 of 8 zero bytes = "AAAAAAAAAAA=".
    const eight_zeros = "AAAAAAAAAAA=";
    const aud = parseAudioContent(testing.allocator, eight_zeros) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(aud.samples);
    try testing.expectEqual(@as(usize, 8), aud.samples.len);

    // A data-URL prefix is tolerated.
    const with_prefix = "data:audio/x-mlx-pcm;base64," ++ eight_zeros;
    const aud2 = parseAudioContent(testing.allocator, with_prefix) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(aud2.samples);
    try testing.expectEqual(@as(usize, 8), aud2.samples.len);

    // 6 decoded bytes is not a whole number of float32s → rejected.
    try testing.expect(parseAudioContent(testing.allocator, "AAAAAAAA") == null);
}

test "video admission bills the largest temporal group" {
    const config = model_mod.ModelConfig{ .qwen_vision = true, .qv_heads = 16, .qv_hidden = 1152, .qv_intermediate = 4304, .qv_out_hidden = 2560 };
    if (!arch_media.claimed(&config)) return;
    const videos = [_]chat_mod.VideoData{.{ .pixels = &.{}, .grid_t = 8, .grid_h = 46, .grid_w = 82 }};
    const patches: u64 = 46 * 82;
    const rows = 8 * patches / 4;
    const old_bill = arch_media.scratchBytes(&config, 8 * patches) + rows * config.qv_out_hidden * 2;
    const floor = arch_media.scratchBytes(&config, patches) + 8 * patches * 3 * 2 * 16 * 16 * 4 + rows * config.qv_out_hidden * 2;
    const bill = visionEncodeBill(&config, &.{}, &videos, rows);
    try std.testing.expectEqual(patches, bill.largest_group_patches);
    try std.testing.expect(bill.bytes < old_bill / 8);
    try std.testing.expect(bill.bytes >= floor);
    try std.testing.expect(towerFitFault(&config, &.{}, &videos, rows, bill.bytes) == null);
    try std.testing.expect(towerFitFault(&config, &.{}, &videos, rows, bill.bytes - 1) != null);
    try std.testing.expect(towerFitFault(&config, &.{}, &videos, rows, old_bill / 8) == null);
    try std.testing.expect(towerFitFault(&config, &.{}, &videos, rows, floor - 1) != null);
}

test "visionEncodeBill covers each measured video peak by >= 25% and within 1.5x" {
    const config = model_mod.ModelConfig{ .qwen_vision = true, .qv_heads = 16, .qv_hidden = 1152, .qv_intermediate = 4304, .qv_out_hidden = 2560 };
    if (!arch_media.claimed(&config)) return;
    // Peak from pixel upload to evaluated output, bytes (`qwen vision ubench`, Sushi-3bpw tower).
    const measured = [_]struct { t: u32, h: u32, w: u32, peak: u64 }{
        .{ .t = 1, .h = 46, .w = 82, .peak = 1_248_628_098 },
        .{ .t = 2, .h = 46, .w = 82, .peak = 1_276_628_354 },
        .{ .t = 4, .h = 46, .w = 82, .peak = 1_332_645_250 },
        .{ .t = 8, .h = 46, .w = 82, .peak = 1_444_679_042 },
        .{ .t = 2, .h = 24, .w = 42, .peak = 172_203_426 },
        .{ .t = 8, .h = 24, .w = 42, .peak = 217_128_354 },
        .{ .t = 2, .h = 96, .w = 96, .peak = 6_237_093_916 },
        .{ .t = 8, .h = 96, .w = 96, .peak = 6_647_611_420 },
    };
    for (measured) |m| {
        const video = [_]chat_mod.VideoData{.{ .pixels = &.{}, .grid_t = m.t, .grid_h = m.h, .grid_w = m.w }};
        const bill = visionEncodeBill(&config, &.{}, &video, m.t * m.h * m.w / 4).bytes;
        try std.testing.expect(bill * 4 >= m.peak * 5);
        try std.testing.expect(bill * 2 <= m.peak * 3);
    }
}

test "GLM vision serving processor carries image and video token budgets without M-RoPE" {
    const cfg = arch_media.testConfig("glm5_next") orelse return;
    const processor = visionPreprocFromConfig(&cfg);
    try std.testing.expect(arch_media.modeNamed("glm5") == processor.mode);
    try std.testing.expectEqual(@as(u32, 14), processor.patch);
    try std.testing.expectEqual(@as(u32, 2), processor.tps);
    try std.testing.expectEqual(@as(u32, 16), processor.min_tokens);
    try std.testing.expectEqual(@as(u32, 8000), processor.max_tokens);
    try std.testing.expectEqual(@as(u32, 240000), processor.max_video_tokens);
    try std.testing.expect(!cfg.qwen_vision);
    const images = [_]chat_mod.ImageData{.{ .pixels = &.{}, .width = 56, .height = 56, .grid_h = 4, .grid_w = 4 }};
    const videos = [_]chat_mod.VideoData{.{ .pixels = &.{}, .grid_t = 2, .grid_h = 4, .grid_w = 4, .fps = 2 }};
    const ids = [_]u32{ 154830, 154854, 154831, 154832, 154855, 154833 };
    const counts = countMediaPlaceholders(&ids, &cfg);
    try std.testing.expectEqual(@as(usize, 1), counts.images);
    try std.testing.expectEqual(@as(usize, 1), counts.videos);
    var tok = Tokenizer.initEmpty(std.testing.allocator);
    defer tok.deinit();
    try tok.special_tokens.put(try std.testing.allocator.dupe(u8, "0.0 seconds"), 1000);
    try tok.special_tokens.put(try std.testing.allocator.dupe(u8, "1.0 seconds"), 1001);
    var placed = try placeMedia(std.testing.allocator, &ids, &cfg, &images, &videos, &.{}, &tok);
    defer placed.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 12), placed.rows);
    try std.testing.expectEqualSlices(u32, &.{ 154830, 154854, 154854, 154854, 154854, 154831, 154832, 154830, 154854, 154854, 154854, 154854, 154831, 1000, 154830, 154854, 154854, 154854, 154854, 154831, 1001, 154833 }, placed.ids);
    const bill = visionEncodeBill(&cfg, &images, &videos, placed.rows);
    try std.testing.expectEqual(@as(u64, 16), bill.largest_group_patches);
    const input_bytes: u64 = 3 * 16 * 3 * 2 * 14 * 14 * 4;
    const output_bytes: u64 = 12 * 4096 * 2;
    try std.testing.expectEqual(arch_media.scratchBytes(&cfg, 16) + input_bytes + 3 * output_bytes, bill.bytes);
}

test "DeepSeek vision serving: the processor carries the release's budgets, a placeholder expands to the whole span, and its encode is billed" {
    const a = std.testing.allocator;
    const cfg = arch_media.testConfig("deepseek_v41") orelse return;
    const vp = visionPreprocFromConfig(&cfg);
    try std.testing.expect(arch_media.modeNamed("dsv41") == vp.mode);
    try std.testing.expectEqual(@as(u32, 14), vp.patch);
    try std.testing.expectEqual(@as(u32, 3), vp.merge);
    try std.testing.expectEqual(@as(u32, 1024), vp.max_tokens);
    try std.testing.expectEqual(@as(u32, 295936), vp.min_pixels);
    try std.testing.expect(cfg.has_vision and !cfg.qwen_vision);

    // 520x390 plans a 34x45 patch grid: 12x15 aligner cells, a newline per row, start and end.
    const images = [_]chat_mod.ImageData{testGridImage(34, 45, "")};
    const ids = [_]u32{ 1, cfg.image_token_id, 2 };
    const counts = countMediaPlaceholders(&ids, &cfg);
    try std.testing.expectEqual(@as(usize, 1), counts.images);
    var placed = try placeMedia(a, &ids, &cfg, &images, &.{}, &.{}, null);
    defer placed.deinit(a);
    try std.testing.expectEqual(@as(usize, 194), placed.rows);
    try std.testing.expectEqual(@as(usize, 196), placed.ids.len);
    for (placed.ids[1..195]) |t| try std.testing.expectEqual(cfg.image_token_id, t);
    try std.testing.expectEqual(@as(usize, 1), placed.items.len);
    try std.testing.expectEqual(@as(usize, 1), placed.items[0].start);

    const bill = visionEncodeBill(&cfg, &images, &.{}, placed.rows);
    try std.testing.expectEqual(@as(u64, 1530), bill.largest_group_patches);
    const input_bytes: u64 = 1530 * 588 * 4;
    const output_bytes: u64 = 194 * 5120 * 2;
    try std.testing.expectEqual(arch_media.scratchBytes(&cfg, 1530) + input_bytes + 3 * output_bytes, bill.bytes);

    // The reserve a streamed load keeps covers the largest image the processor admits.
    const reserve = arch_media.largestImageEncodeBytes(&cfg);
    var largest: u64 = 0;
    for ([_][2]u32{ .{ 1920, 1080 }, .{ 4000, 3000 }, .{ 7000, 1000 }, .{ 1000, 7000 }, .{ 640, 640 }, .{ 14, 14 } }) |s| {
        const plan = arch_media.planImage(vp, s[0], s[1]).?;
        const img = [_]chat_mod.ImageData{testGridImage(plan.grid_h, plan.grid_w, "")};
        const rows = arch_media.imageRows(&cfg, vp.merge, plan.grid_h, plan.grid_w);
        const one = visionEncodeBill(&cfg, &img, &.{}, rows).bytes;
        try std.testing.expect(one <= reserve);
        largest = @max(largest, one);
    }
    try std.testing.expect(largest * 10 >= reserve * 8);
}

test "DeepSeek's image-encode bill, which is also its transient cap, covers a quarter over the measured peak" {
    const cfg = arch_media.testConfig("deepseek_v41") orelse return;
    // One 1031-token image of 8463 patches peaked at 1.111 GiB of MLX's own bytes (binary 26a28040, budget 108).
    const images = [_]chat_mod.ImageData{testGridImage(91, 93, "")};
    // Less the 0.052 GiB a decode forward holds before the encode starts: the cap is over that level.
    const added: u64 = 1_137_000_000;
    try std.testing.expect(visionEncodeBill(&cfg, &images, &.{}, 1031).bytes >= added * 5 / 4);
    try std.testing.expect(arch_media.largestImageEncodeBytes(&cfg) >= added * 5 / 4);
}

const test_gif_2x2 = [_]u8{ 71, 73, 70, 56, 57, 97, 2, 0, 2, 0, 129, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 44, 0, 0, 0, 0, 2, 0, 2, 0, 0, 2, 3, 68, 52, 5, 0, 59 };
const test_bmp_2x2 = [_]u8{ 66, 77, 70, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 40, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 24, 0, 0, 0, 0, 0, 16, 0, 0, 0, 19, 11, 0, 0, 19, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 255, 255, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0 };

test "image input decodes GIF and BMP: red, green over blue, white" {
    const a = std.testing.allocator;
    const want = [_]u8{ 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 };
    for ([_][]const u8{ &test_gif_2x2, &test_bmp_2x2 }) |bytes| {
        const img = decodeRgbOwned(a, bytes) orelse return error.DecodeFailed;
        defer img.deinit(a);
        try std.testing.expectEqual(@as(u32, 2), img.w);
        try std.testing.expectEqual(@as(u32, 2), img.h);
        try std.testing.expectEqualSlices(u8, &want, img.rgb);
        const size = imageHeaderSize(bytes) orelse return error.DecodeFailed;
        try std.testing.expectEqual(@as(u32, 2), size.w);
        try std.testing.expectEqual(@as(u32, 2), size.h);
    }
}

fn pinOfImage(img: chat_mod.ImageData) [5]u64 {
    return .{ img.width, img.height, img.grid_h, img.grid_w, std.hash.Wyhash.hash(0, img.pixels) };
}

test "an image decodes to the pixels, size and grid each processor has always made of it" {
    const a = std.testing.allocator;
    const procs = processors();
    const rows = [_]struct { vp: ?chat_mod.VisionPreproc, url: []const u8, want: [5]u64 }{
        .{ .vp = procs.qwen, .url = test_png_0, .want = .{ 96, 64, 4, 6, 4149077796133081678 } },
        .{ .vp = procs.qwen, .url = test_png_1, .want = .{ 64, 64, 4, 4, 2194103195719558942 } },
        .{ .vp = procs.mimo, .url = test_png_0, .want = .{ 128, 96, 6, 8, 9862854407119173112 } },
        .{ .vp = procs.mimo, .url = test_png_1, .want = .{ 128, 96, 6, 8, 4374061203260551084 } },
        .{ .vp = procs.glm5, .url = test_png_0, .want = .{ 140, 112, 8, 10, 5397997143288389027 } },
        .{ .vp = procs.glm5, .url = test_png_1, .want = .{ 140, 112, 8, 10, 6535369521751602873 } },
        .{ .vp = procs.dsv41, .url = test_png_0, .want = .{ 630, 476, 34, 45, 15322854265658043389 } },
        .{ .vp = procs.dsv41, .url = test_png_1, .want = .{ 630, 476, 34, 45, 811190763718401708 } },
    };
    for (rows) |r| {
        const img = parseImageUrlContent(a, r.url, r.vp orelse continue) orelse return error.DecodeFailed;
        defer a.free(img.pixels);
        try std.testing.expectEqual(r.want, pinOfImage(img));
    }
}

test "a video decodes to the temporal groups its processor has always made, and a tower without video refuses it" {
    const a = std.testing.allocator;
    const procs = processors();
    const frames = [_][]const u8{ test_png_0, test_png_0, test_png_0 };
    const rows = [_]struct { vp: ?chat_mod.VisionPreproc, want: ?[4]u64 }{
        .{ .vp = procs.qwen, .want = .{ 2, 4, 6, 9758287172417293698 } },
        .{ .vp = procs.mimo, .want = null },
        .{ .vp = procs.glm5, .want = .{ 2, 6, 8, 14908883078156105200 } },
        .{ .vp = procs.dsv41, .want = null },
    };
    for (rows) |r| {
        var list = std.ArrayList(chat_mod.VideoData).empty;
        defer list.deinit(a);
        const ok = appendVideoUrlContent(a, &list, &frames, r.vp orelse continue);
        try std.testing.expectEqual(r.want != null, ok);
        if (!ok) continue;
        defer a.free(list.items[0].pixels);
        const v = list.items[0];
        try std.testing.expectEqual(r.want.?, [4]u64{ v.grid_t, v.grid_h, v.grid_w, std.hash.Wyhash.hash(0, v.pixels) });
    }
    // Step-5 decodes 3 overview frames (728x728 CHW float32 each, matching single-image overview pixels).
    if (procs.step5) |vp| {
        var list = std.ArrayList(chat_mod.VideoData).empty;
        defer list.deinit(a);
        try std.testing.expect(appendVideoUrlContent(a, &list, &frames, vp));
        defer a.free(list.items[0].pixels);
        const v = list.items[0];
        try std.testing.expectEqual(@as(u32, 3), v.grid_t);
        try std.testing.expectEqual(@as(u32, 52), v.grid_h);
        try std.testing.expectEqual(@as(u32, 52), v.grid_w);
        const frame_bytes: usize = 3 * 728 * 728 * @sizeOf(f32);
        try std.testing.expectEqual(3 * frame_bytes, v.pixels.len);
        const img = parseImageUrlContent(a, test_png_0, vp) orelse return error.DecodeFailed;
        defer a.free(img.pixels);
        for (0..3) |fi| {
            try std.testing.expectEqualSlices(u8, img.pixels, v.pixels[fi * frame_bytes ..][0..frame_bytes]);
        }
    }
}

test "M-RoPE positions of a prompt's blocks exist only for a tower that declares them" {
    const a = std.testing.allocator;
    var cfgs = fx.towerConfigs();
    const ids = [_]u32{ 1, 7, 9, 9, 9, 9, 6, 2, 7, 8, 8, 6, 3 };
    const images = [_]chat_mod.ImageData{testGridImage(4, 4, "a")};
    const videos = [_]chat_mod.VideoData{.{ .pixels = "v", .grid_t = 2, .grid_h = 2, .grid_w = 2 }};
    if (cfgs[0]) |*cfg| {
        cfg.image_token_id = 9;
        cfg.video_token_id = 8;
        cfg.vision_start_token_id = 7;
        const qwen = try arch_media.mropePositions(a, &ids, &images, &videos, cfg);
        defer if (qwen.pos) |p| a.free(p);
        try std.testing.expectEqual(@as(usize, 13), qwen.total);
        try std.testing.expectEqual(@as(i32, -2), qwen.delta);
        try std.testing.expectEqual(@as(u64, 2718383550012186370), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(qwen.pos.?)));
    }
    if (cfgs[1]) |*cfg| {
        cfg.image_token_id = 9;
        const mimo = try arch_media.mropePositions(a, &ids, &images, &videos, cfg);
        try std.testing.expectEqual(@as(?[]const i32, null), mimo.pos);
    }
}

test "the reserve a streamed load keeps for the largest image is pinned per tower" {
    const cfgs = fx.towerConfigs();
    const want = [_]u64{ 1770396672, 2256535552, 5814411264 };
    for (cfgs, want) |row, bytes| {
        const cfg = row orelse continue;
        try std.testing.expectEqual(bytes, arch_media.largestImageEncodeBytes(&cfg));
    }
    const full = arch_media.testConfig("deepseek_v41") orelse return;
    const dsv: model_mod.ModelConfig = .{ .model_type = "deepseek_v41", .dsv41 = full.dsv41 };
    try std.testing.expectEqual(@as(u64, 123627520), arch_media.largestImageEncodeBytes(&dsv));
}

test "a chat history call whose arguments are a JSON object keeps them" {
    var t = try testOpenAiWire(
        \\{"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":{"path":"a.txt","n":2}}},
        \\{"id":"c2","type":"function","function":{"name":"g","arguments":"{\"k\":1}"}}]}]}
    );
    defer t.parsed.deinit();
    defer t.wire.deinit();
    const calls = t.wire.messages.items[0].tool_calls.?;
    try std.testing.expectEqualStrings("{\"path\":\"a.txt\",\"n\":2}", calls[0].arguments);
    try std.testing.expectEqualStrings("{\"k\":1}", calls[1].arguments);
}

test "a body past the image limit is refused with both counts" {
    var body = std.ArrayList(u8).empty;
    defer body.deinit(std.testing.allocator);
    try body.appendSlice(std.testing.allocator, "{\"messages\":[{\"role\":\"user\",\"content\":[");
    for (0..chat_mod.MAX_REQUEST_IMAGES + 1) |i| {
        if (i > 0) try body.append(std.testing.allocator, ',');
        try body.appendSlice(std.testing.allocator, "{\"type\":\"image_url\",\"image_url\":{\"url\":\"http://x/y.png\"}}");
    }
    try body.appendSlice(std.testing.allocator, "]}]}");
    var t = try testOpenAiWire(body.items);
    defer t.parsed.deinit();
    defer t.wire.deinit();
    var want_buf: [96]u8 = undefined;
    const want = try std.fmt.bufPrint(&want_buf, "the request carries {d} images; at most {d} are accepted", .{ chat_mod.MAX_REQUEST_IMAGES + 1, chat_mod.MAX_REQUEST_IMAGES });
    try std.testing.expectEqualStrings(want, t.wire.media.refusal().?.text());
}

test "a long agent session's 65 images pass the image limit" {
    var body = std.ArrayList(u8).empty;
    defer body.deinit(std.testing.allocator);
    try body.appendSlice(std.testing.allocator, "{\"messages\":[{\"role\":\"user\",\"content\":[");
    for (0..65) |i| {
        if (i > 0) try body.append(std.testing.allocator, ',');
        try body.appendSlice(std.testing.allocator, "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACQAAAAUCAIAAABqGAhiAAAALUlEQVR42mM4ISdHBpIjSxvDqGWjlo1aNswsI0/fhw8iZKBRy0YtG7VsmFkGAGi0hC5b6HVfAAAAAElFTkSuQmCC\"}}");
    }
    try body.appendSlice(std.testing.allocator, "]}]}");
    var t = try testOpenAiWire(body.items);
    defer t.parsed.deinit();
    defer t.wire.deinit();
    try std.testing.expect(t.wire.media.refusal() == null);
}

fn craftedPngHeaderBytes(a: std.mem.Allocator, w: u32, h: u32) ![]u8 {
    var png = std.ArrayList(u8).empty;
    defer png.deinit(a);
    try png.appendSlice(a, &.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a });
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    @memcpy(ihdr[8..13], &[_]u8{ 8, 0, 0, 0, 0 });
    const idat = [_]u8{ 0x78, 0x01 };
    for ([_]struct { []const u8, []const u8 }{ .{ "IHDR", &ihdr }, .{ "IDAT", &idat }, .{ "IEND", "" } }) |chunk| {
        var word: [4]u8 = undefined;
        std.mem.writeInt(u32, &word, @intCast(chunk[1].len), .big);
        try png.appendSlice(a, &word);
        const body_at = png.items.len;
        try png.appendSlice(a, chunk[0]);
        try png.appendSlice(a, chunk[1]);
        std.mem.writeInt(u32, &word, std.hash.Crc32.hash(png.items[body_at..]), .big);
        try png.appendSlice(a, &word);
    }
    return png.toOwnedSlice(a);
}

fn craftedWebpVp8xHeaderBytes(w: u32, h: u32) [30]u8 {
    var buf: [30]u8 = @splat(0);
    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], 22, .little);
    @memcpy(buf[8..16], "WEBPVP8X");
    std.mem.writeInt(u32, buf[16..20], 10, .little);
    const wm1 = w - 1;
    const hm1 = h - 1;
    buf[24] = @truncate(wm1);
    buf[25] = @truncate(wm1 >> 8);
    buf[26] = @truncate(wm1 >> 16);
    buf[27] = @truncate(hm1);
    buf[28] = @truncate(hm1 >> 8);
    buf[29] = @truncate(hm1 >> 16);
    return buf;
}

fn dataUrlOf(a: std.mem.Allocator, mime: []const u8, bytes: []const u8) ![]u8 {
    const out = try a.alloc(u8, mime.len + std.base64.standard.Encoder.calcSize(bytes.len));
    @memcpy(out[0..mime.len], mime);
    _ = std.base64.standard.Encoder.encode(out[mime.len..], bytes);
    return out;
}

test "H-01: oversized PNG and WebP headers are refused with 400 before decode allocation" {
    const a = std.testing.allocator;
    // Tiny crafted PNG headers (~59 B): one exceeding edge cap (65000x16000) and one within edge cap but > 64 MP (10000x10000).
    const png_edge = try craftedPngHeaderBytes(a, 65000, 16000);
    defer a.free(png_edge);
    const png_mp = try craftedPngHeaderBytes(a, 10000, 10000);
    defer a.free(png_mp);
    const png_65k = try craftedPngHeaderBytes(a, 65000, 65000);
    defer a.free(png_65k);
    // Tiny crafted 30-byte WebP VP8X headers: 65000x65000 and 10000x10000.
    const webp_65k = craftedWebpVp8xHeaderBytes(65000, 65000);
    const webp_mp = craftedWebpVp8xHeaderBytes(10000, 10000);
    // Tiny crafted 15-byte JPEG SOF0 header declaring 65000x65000 (0xFDE8 x 0xFDE8).
    const jpeg_65k = [_]u8{
        0xff, 0xd8, // SOI
        0xff, 0xc0, 0x00, 0x0b, // SOF0, length 11
        0x08, // 8-bit precision
        0xfd, 0xe8, // height = 65000
        0xfd, 0xe8, // width = 65000
        0x01, 0x01, 0x11, 0x00, // 1 component
    };

    try std.testing.expect(imageHeaderSize(png_edge) == null);
    try std.testing.expect(imageHeaderSize(png_mp) == null);
    try std.testing.expect(imageHeaderSize(png_65k) == null);
    try std.testing.expect(imageHeaderSize(&webp_65k) == null);
    try std.testing.expect(imageHeaderSize(&webp_mp) == null);
    try std.testing.expect(imageHeaderSize(&jpeg_65k) == null);

    // decodeRgbOwned must refuse BEFORE touching the allocator (0 allocations).
    var no_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    for ([_][]const u8{ png_edge, png_mp, png_65k, &webp_65k, &webp_mp, &jpeg_65k }) |raw| {
        try std.testing.expect(decodeRgbOwned(no_alloc.allocator(), raw) == null);
        try std.testing.expectEqual(@as(usize, 0), no_alloc.alloc_index);
    }

    // End-to-end wire parse returns a clean HTTP 400 refusal without admitting the image.
    const png_url = try dataUrlOf(a, "data:image/png;base64,", png_edge);
    defer a.free(png_url);
    const webp_url = try dataUrlOf(a, "data:image/webp;base64,", &webp_65k);
    defer a.free(webp_url);
    const jpeg_url = try dataUrlOf(a, "data:image/jpeg;base64,", &jpeg_65k);
    defer a.free(jpeg_url);
    for ([_][]const u8{ png_url, webp_url, jpeg_url }) |url| {
        const body = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}}]}}]}}", .{url});
        defer a.free(body);
        var t = try testOpenAiWire(body);
        defer t.parsed.deinit();
        defer t.wire.deinit();
        const fault = t.wire.media.refusal() orelse return error.TestExpectedRefusal;
        try std.testing.expectEqual(@as(u16, 400), fault.code());
        try std.testing.expect(!fault.server_error);
        try std.testing.expect(std.mem.indexOf(u8, fault.text(), "16384") != null);
    }
}

test "H-01: WebP opaque decode stays straight RGB and transparent WebP composites onto white" {
    const a = std.testing.allocator;
    // 2x2 opaque VP8L: [(200,40,20), (10,20,30), (40,50,60), (70,80,90)]
    const opaque_webp = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0x34, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
        0x28, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x40, 0x00, 0x00, 0x1f, 0x20, 0x16, 0x4c, 0x24, 0xba, 0xe7,
        0x8f, 0x14, 0x9a, 0x58, 0x30, 0xf9, 0x83, 0x18, 0x6c, 0xe4, 0xf7, 0xd0, 0x9d, 0xff, 0x28, 0x01,
        0x3e, 0x90, 0x49, 0xdb, 0x86, 0xda, 0xee, 0x5a, 0x44, 0xff, 0x63, 0x07,
    };
    // 2x2 RGBA VP8L: [(200,40,20,0), (200,40,20,128), (200,40,20,255), (0,0,0,0)]
    const transparent_webp = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0x2a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
        0x1e, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x40, 0x00, 0x10, 0x1f, 0x30, 0x28, 0x83, 0x3c, 0x14, 0x02,
        0x82, 0xa2, 0xe7, 0x4c, 0x0f, 0x38, 0x8c, 0x40, 0x26, 0x6d, 0x1b, 0x6a, 0xbb, 0x6b, 0x11, 0xfd,
        0x8f, 0x0f,
    };

    const op_hdr = probeImageHeader(&opaque_webp);
    try std.testing.expect(op_hdr == .ok and op_hdr.ok.codec == .webp and !op_hdr.ok.has_alpha);
    const op_dec = decodeRgbOwned(a, &opaque_webp) orelse return error.TestUnexpectedResult;
    defer a.free(op_dec.rgb);
    try std.testing.expectEqual(@as(u32, 2), op_dec.w);
    try std.testing.expectEqual(@as(u32, 2), op_dec.h);
    try std.testing.expectEqualSlices(u8, &[_]u8{
        200, 40, 20, 10, 20, 30,
        40,  50, 60, 70, 80, 90,
    }, op_dec.rgb);

    const tr_hdr = probeImageHeader(&transparent_webp);
    try std.testing.expect(tr_hdr == .ok and tr_hdr.ok.codec == .webp and tr_hdr.ok.has_alpha);
    const tr_dec = decodeRgbOwned(a, &transparent_webp) orelse return error.TestUnexpectedResult;
    defer a.free(tr_dec.rgb);
    try std.testing.expectEqual(@as(u32, 2), tr_dec.w);
    try std.testing.expectEqual(@as(u32, 2), tr_dec.h);
    // alpha=0 -> white (255,255,255); alpha=128 -> (200*128 + 255*127)/255 = (227, 147, 137); alpha=255 -> (200,40,20).
    try std.testing.expectEqualSlices(u8, &[_]u8{
        255, 255, 255, 227, 147, 137,
        200, 40,  20,  255, 255, 255,
    }, tr_dec.rgb);

    // BUG-1d: Simple VP8L with header hint bit 28 (alpha_is_used) cleared to 0 still has alpha=0 pixels
    // and MUST composite onto white (not leak raw RGB (200, 40, 20)).
    var vp8l_hint0 = transparent_webp;
    vp8l_hint0[24] = 0x00;
    const h0_hdr = probeImageHeader(&vp8l_hint0);
    try std.testing.expect(h0_hdr == .ok and h0_hdr.ok.codec == .webp and h0_hdr.ok.can_have_alpha);
    const h0_dec = decodeRgbOwned(a, &vp8l_hint0) orelse return error.TestUnexpectedResult;
    defer a.free(h0_dec.rgb);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 255, 255, 255 }, h0_dec.rgb[0..3]);

    // BUG-1a: VP8X(flags=0) + VP8L(has_alpha=true) reports has_alpha=true and composites onto white.
    const vp8l_chunk = transparent_webp[12..];
    var vp8x_vp8l = try a.alloc(u8, 30 + vp8l_chunk.len);
    defer a.free(vp8x_vp8l);
    @memcpy(vp8x_vp8l[0..4], "RIFF");
    std.mem.writeInt(u32, vp8x_vp8l[4..8], @intCast(4 + 18 + vp8l_chunk.len), .little);
    @memcpy(vp8x_vp8l[8..16], "WEBPVP8X");
    std.mem.writeInt(u32, vp8x_vp8l[16..20], 10, .little);
    @memset(vp8x_vp8l[20..30], 0);
    vp8x_vp8l[24] = 1; // w=2
    vp8x_vp8l[27] = 1; // h=2
    @memcpy(vp8x_vp8l[30..], vp8l_chunk);
    const a1_hdr = probeImageHeader(vp8x_vp8l);
    try std.testing.expect(a1_hdr == .ok and a1_hdr.ok.has_alpha and a1_hdr.ok.can_have_alpha);
    const a1_dec = decodeRgbOwned(a, vp8x_vp8l) orelse return error.TestUnexpectedResult;
    defer a.free(a1_dec.rgb);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 255, 255, 255 }, a1_dec.rgb[0..3]);

    // BUG-1b: VP8X(flags=0) + ALPH + VP8 reports has_alpha=true and composites onto white.
    var vp8x_alph = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0x74, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58,
        0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x41, 0x4c,
        0x50, 0x48, 0x22, 0x00, 0x00, 0x00, 0x01, 0xb9, 0x22, 0x44, 0xf4, 0x3f, 0xa0, 0xb6, 0x6d, 0x1b,
        0xc6, 0xf5, 0xff, 0xaf, 0xe3, 0x29, 0x7b, 0xc4, 0x04, 0x10, 0x4c, 0xd2, 0x54, 0xdb, 0x31, 0x28,
        0x76, 0xbf, 0xd5, 0x30, 0x16, 0x6f, 0xaf, 0x00, 0x56, 0x50, 0x38, 0x20, 0x2c, 0x00, 0x00, 0x00,
        0xf0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x0f, 0x00, 0x0b, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0, 0x02,
        0x74, 0xba, 0x01, 0xf8, 0x00, 0x04, 0xc8, 0x00, 0x00, 0xfe, 0x97, 0x17, 0xff, 0x20, 0xb9, 0x61,
        0x75, 0xc8, 0xd7, 0xfe, 0x71, 0x2a, 0x20, 0x93, 0x79, 0x80, 0x00, 0x00,
    };
    const b1_hdr = probeImageHeader(&vp8x_alph);
    try std.testing.expect(b1_hdr == .ok and b1_hdr.ok.has_alpha and b1_hdr.ok.can_have_alpha);
    const b1_dec = decodeRgbOwned(a, &vp8x_alph) orelse return error.TestUnexpectedResult;
    defer a.free(b1_dec.rgb);
    // Compare against RGBA + compositeRgbaOntoWhite ground truth.
    var b1_rgba: [15 * 11 * 4]u8 = undefined;
    _ = webp.decodeRgbaInto(&vp8x_alph, &b1_rgba) orelse return error.TestUnexpectedResult;
    var b1_expected: [15 * 11 * 3]u8 = undefined;
    compositeRgbaOntoWhite(&b1_expected, &b1_rgba, 15 * 11);
    try std.testing.expectEqualSlices(u8, &b1_expected, b1_dec.rgb);

    // BUG-1c: Animated WebP VP8X(flags=0x02) with offset ANMF composites transparent Frame-0 canvas onto white.
    var anim_webp = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0xf4, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58,
        0x0a, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x41, 0x4e,
        0x49, 0x4d, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x4e, 0x4d, 0x46,
        0x8c, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x01, 0x00, 0x00, 0x07, 0x00, 0x00, 0x07, 0x00, 0x00,
        0x64, 0x00, 0x00, 0x00, 0x56, 0x50, 0x38, 0x4c, 0x73, 0x00, 0x00, 0x00, 0x2f, 0x07, 0xc0, 0x01,
        0x10, 0xb9, 0x32, 0x44, 0xf4, 0x3f, 0x76, 0x45, 0x28, 0x42, 0xf4, 0x3f, 0x0c, 0x0c, 0x22, 0x49,
        0x8a, 0xd3, 0xf2, 0x28, 0xdc, 0xa1, 0x0f, 0xbc, 0x7c, 0x89, 0x88, 0x5b, 0x03, 0x69, 0xdb, 0x44,
        0xde, 0xb8, 0xbb, 0xeb, 0xdb, 0xbd, 0x5c, 0x71, 0xdb, 0xb6, 0x51, 0xd2, 0x43, 0x1e, 0xae, 0xfb,
        0x77, 0x0c, 0x0d, 0x90, 0x97, 0x81, 0xb4, 0x6d, 0xb2, 0xfd, 0xf7, 0xaf, 0xf4, 0x1e, 0xc8, 0x26,
        0x6d, 0x96, 0x24, 0xed, 0x29, 0xfb, 0x3b, 0x8e, 0x29, 0xcd, 0x54, 0x4a, 0xf3, 0x0b, 0xe0, 0x18,
        0xe0, 0xe3, 0x02, 0xe6, 0xc6, 0x3e, 0x46, 0x52, 0x22, 0xca, 0x14, 0x70, 0x9d, 0x7e, 0xba, 0x68,
        0x0a, 0xe0, 0x63, 0x4b, 0x3e, 0xb0, 0xfd, 0xd0, 0x08, 0x24, 0x88, 0xed, 0x7f, 0xb3, 0x05, 0x00,
        0x41, 0x4e, 0x4d, 0x46, 0x34, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x00,
        0x00, 0x0b, 0x00, 0x00, 0x64, 0x00, 0x00, 0x02, 0x56, 0x50, 0x38, 0x4c, 0x1b, 0x00, 0x00, 0x00,
        0x2f, 0x0f, 0xc0, 0x02, 0x10, 0x0f, 0x70, 0x0a, 0xd0, 0x2b, 0x48, 0x5f, 0xc1, 0xe3, 0x81, 0xff,
        0xc1, 0x83, 0xcf, 0x30, 0x47, 0xf4, 0x3f, 0x1e, 0x1e, 0x1e, 0x00, 0x00,
    };
    const c1_hdr = probeImageHeader(&anim_webp);
    try std.testing.expect(c1_hdr == .ok and c1_hdr.ok.has_alpha and c1_hdr.ok.can_have_alpha);
    const c1_dec = decodeRgbOwned(a, &anim_webp) orelse return error.TestUnexpectedResult;
    defer a.free(c1_dec.rgb);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 255, 255, 255 }, c1_dec.rgb[0..3]);

    // BUG-2 (Finding 11): Corrupt VP8X header (riff_size=0, chunk_size=0, dims=65000x65000)
    // must classify as .unreadable, NOT .too_large.
    var corrupt_vp8x = craftedWebpVp8xHeaderBytes(65000, 65000);
    std.mem.writeInt(u32, corrupt_vp8x[4..8], 0, .little);
    std.mem.writeInt(u32, corrupt_vp8x[16..20], 0, .little);
    try std.testing.expectEqual(ImageHeaderResult.unreadable, probeImageHeader(&corrupt_vp8x));

    // Simple opaque VP8 stays on direct RGB path (!has_alpha and !can_have_alpha).
    const simple_vp8 = [_]u8{
        0x52, 0x49, 0x46, 0x46, 0x4c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
        0x40, 0x00, 0x00, 0x00, 0xb0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x04, 0x00, 0x04, 0x00, 0x02, 0x00,
        0x34, 0x25, 0x98, 0x02, 0x74, 0x01, 0x0e, 0xfe, 0x02, 0xec, 0x00, 0xfd, 0xc7, 0x11, 0xec, 0xfe,
        0x08, 0x02, 0x60, 0xca, 0x2e, 0x09, 0xc2, 0x85, 0x90, 0xff, 0xb5, 0x8b, 0x7f, 0x50, 0x1f, 0x7f,
        0xfe, 0x57, 0x6a, 0x8f, 0x68, 0x3e, 0x7d, 0xfd, 0x8e, 0x4c, 0x54, 0x7d, 0x3f, 0x7b, 0x17, 0xdf,
        0xff, 0x90, 0x00, 0x00,
    };
    const vp8_hdr = probeImageHeader(&simple_vp8);
    try std.testing.expect(vp8_hdr == .ok and vp8_hdr.ok.codec == .webp and !vp8_hdr.ok.has_alpha and !vp8_hdr.ok.can_have_alpha);
    const vp8_dec = decodeRgbOwned(a, &simple_vp8) orelse return error.TestUnexpectedResult;
    defer a.free(vp8_dec.rgb);
    try std.testing.expectEqual(@as(u32, 4), vp8_dec.w);
    try std.testing.expectEqual(@as(u32, 4), vp8_dec.h);
}

test "H-01: oversized video frame count is refused with 400 before decoding frames" {
    const a = std.testing.allocator;
    const procs = processors();
    const vp = procs.qwen orelse procs.glm5 orelse return;
    var body = std.ArrayList(u8).empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"fps\":2,\"frames\":[");
    for (0..257) |i| {
        if (i > 0) try body.append(a, ',');
        try body.appendSlice(a, "\"data:image/png;base64," ++ test_png_red ++ "\"");
    }
    try body.appendSlice(a, "]}}]}]}");
    const parsed = try request_parse.parseSpelled(a, body.items);
    defer parsed.deinit();
    var wire = WireMessages.init(a);
    defer wire.deinit();
    const msgs = parsed.value.object.get("messages").?.array.items;
    try readOpenAiMessages(&wire, msgs, vp);
    const fault = wire.media.refusal() orelse return error.TestExpectedRefusal;
    try std.testing.expectEqual(@as(u16, 400), fault.code());
    try std.testing.expect(!fault.server_error);
    try std.testing.expect(std.mem.indexOf(u8, fault.text(), "frames") != null);
}

test "H-01: video total pixel budget and oversized frame headers are refused before pixel decode" {
    const a = std.testing.allocator;
    const procs = processors();
    const vp = procs.qwen orelse procs.glm5 orelse return;
    // 17 frames of 4096x4096 PNG headers = 272 MiPx > MAX_VIDEO_SOURCE_PIXELS (256 MiPx), refused in pass 1.
    const png_4k = try craftedPngHeaderBytes(a, 4096, 4096);
    defer a.free(png_4k);
    const url_4k = try dataUrlOf(a, "data:image/png;base64,", png_4k);
    defer a.free(url_4k);
    var frames_4k: [17][]const u8 = @splat(url_4k);
    try std.testing.expectEqual(VideoDecodeOutcome.pixel_budget_exceeded, decodeVideoUrlContentChecked(a, &frames_4k, vp, MAX_VIDEO_OUTPUT_PIXELS));

    // A single frame declaring 65000x65000 WebP header is refused as frame_too_large before pixel decode.
    const webp_65k = craftedWebpVp8xHeaderBytes(65000, 65000);
    const url_webp = try dataUrlOf(a, "data:image/webp;base64,", &webp_65k);
    defer a.free(url_webp);
    const frames_webp = [_][]const u8{url_webp};
    try std.testing.expectEqual(VideoDecodeOutcome.frame_too_large, decodeVideoUrlContentChecked(a, &frames_webp, vp, MAX_VIDEO_OUTPUT_PIXELS));
}

test "H-01: DecodeGate caps concurrent multi-hundred-MiB image decodes across 8 threads" {
    var gate: DecodeGate = .{ .max_workers = 8, .max_bytes = MAX_CONCURRENT_DECODE_BYTES };
    const per_worker: u64 = 256 * 1024 * 1024; // 256 MiB each -> at most 2 concurrent under 512 MiB cap
    const Worker = struct {
        fn run(g: *DecodeGate, bytes: u64) void {
            g.acquire(bytes);
            defer g.release(bytes);
            // Brief spin/yield so overlapping threads actually contend on the gate.
            var i: usize = 0;
            while (i < 50_000) : (i += 1) std.mem.doNotOptimizeAway(i);
        }
    };
    var threads: [8]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, Worker.run, .{ &gate, per_worker });
    for (threads) |th| th.join();
    try std.testing.expectEqual(@as(usize, 0), gate.active_workers);
    try std.testing.expectEqual(@as(u64, 0), gate.active_bytes);
    try std.testing.expect(gate.peak_bytes <= MAX_CONCURRENT_DECODE_BYTES);
    try std.testing.expect(gate.peak_workers <= 2);
}

// Tiny 3-frame (red/green/blue) 16x16 1.5s H.264 MP4 (1,039 bytes) synthesized with AVFoundation.
const test_mp4_rgb_3f = "data:video/mp4;base64,AAAAHGZ0eXBtcDQyAAAAAWlzb21tcDQxbXA0MgAAAAFtZGF0AAAAAAAAAS4AAAA2BgUtR1ZK3FxMQz+U78URPNFDqAEAAAMAAQMAAAMAAQIAAD6ACwAAAwAAAwAAAwJ2DAORPwGAAAAAMyW4IAEvyRbgT/0HH0YJRZS15AFaMyNxeeESwVVuMPjtaCjUInPuiaHW9XOgAAFjAZ6OPgAAABoGBRVHVkrcXExDP5TvxRE80UOoAwAAAwABgAAAADMluBAAS//JFuBP2NWZQSI3/djACpkkLhPEZAuT+GR/2FsWYYh0VD7G4Qe8DAACDgF8ZNkAAAAaBgUVR1ZK3FxMQz+U78URPNFDqAMAAAMAAYAAAAA2JbgYAEv/yRbgT//opkyooPclUYAjHuoYAoJBrsDL80PKVXUOhuDW3Gu/ngRqBk8gBIAFrNu+AAACxW1vb3YAAABsbXZoZAAAAADnNntn5zZ7ZwAAAlgAAAOEAAEAAAEAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAJRdHJhawAAAFx0a2hkAAAAAec2e2fnNntnAAAAAQAAAAAAAAOEAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAQAAAAAAQAAAAEAAAAAAAJGVkdHMAAAAcZWxzdAAAAAAAAAABAAADhAAAAAAAAQAAAAAByW1kaWEAAAAgbWRoZAAAAADnNntn5zZ7ZwAAAlgAAAOEVcQAAAAAADFoZGxyAAAAAAAAAAB2aWRlAAAAAAAAAAAAAAAAQ29yZSBNZWRpYSBWaWRlbwAAAAFwbWluZgAAABR2bWhkAAAAAQAAAAAAAAAAAAAAJGRpbmYAAAAcZHJlZgAAAAAAAAABAAAADHVybCAAAAABAAABMHN0YmwAAAChc3RzZAAAAAAAAAABAAAAkWF2YzEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAEAAQAEgAAABIAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAY//8AAAAnYXZjQwFkAAv/4QAMJ2QAC6xXDDeBZgpQAQAEKO48sP34+AAAAAAKZmllbAEAAAAACmNocm0AAAAAABhzdHRzAAAAAAAAAAEAAAADAAABLAAAAA9zZHRwAAAAACgoKAAAAChzdHNjAAAAAAAAAAIAAAABAAAAAgAAAAEAAAACAAAAAQAAAAEAAAAgc3RzegAAAAAAAAAAAAAAAwAAAHEAAABVAAAAWAAAABhzdGNvAAAAAAAAAAIAAAAsAAAA8g==";

test "Step-5 vision serving: crops + delimiters expand into lazy tiles, detail low/high/auto and invalid detail work cleanly" {
    const a = std.testing.allocator;
    var cfg = arch_media.testConfig("step5_vl") orelse return;
    const vp = visionPreprocFromConfig(&cfg);
    try std.testing.expect(arch_media.modeNamed("step5") == vp.mode);
    try std.testing.expect(arch_media.hasVideo(vp));

    // 1. End-to-end readOpenAiMessages -> prepareRequestMedia with one overview-only image (test_png_0: 40x30)
    //    and one elongated multi-crop image (test_png_2: 33x57 -> 1x2 crops + overview = 331 visual rows).
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const specials = [_]struct { []const u8, u32 }{
        .{ "<im_start>", 128000 },
        .{ "<im_patch>", 128001 },
        .{ "<im_end>", 128002 },
        .{ "<patch_start>", 128003 },
        .{ "<patch_newline>", 128004 },
        .{ "<patch_end>", 128005 },
    };
    for (specials) |sp| {
        const key = try a.dupe(u8, sp[0]);
        errdefer a.free(key);
        try tok.special_tokens.ensureUnusedCapacity(1);
        tok.special_tokens.putAssumeCapacity(key, sp[1]);
    }

    const body = "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ test_png_0 ++ "\"}}," ++
        "{\"type\":\"text\",\"text\":\"vs\"}," ++
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ test_png_2 ++ "\"}}" ++
        "]}]}";
    const parsed = try request_parse.parseSpelled(a, body);
    defer parsed.deinit();
    var wire = WireMessages.init(a);
    defer wire.deinit();
    try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, vp);
    try std.testing.expect(wire.media.refusal() == null);

    var entry = model_registry_mod.LoadedModel{
        .allocator = a,
        .id = "step5",
        .path = "",
        .bytes_on_disk = 0,
        .arch_hint = .static("step5_vl"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = &tok,
        .chat_config = null,
        .vision_encoder = @ptrFromInt(0x1000),
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };

    const img_tok = cfg.image_token_id;
    var ids = try a.dupe(u32, &.{ 10, img_tok, 20, img_tok, 30 });
    defer a.free(ids);

    var ready = switch (try prepareRequestMedia(a, &entry, wire.messages.items, &ids, 1 << 20)) {
        .ready => |r| r,
        .refused => return error.UnexpectedStep5Refusal,
    };
    defer ready.deinit(a);

    // Token layout: 10 + (<im_start> + 169*<im_patch> + <im_end>) + 20
    //   + (<patch_start> + 81*<im_patch> + <patch_end> + <patch_newline>
    //      + <patch_start> + 81*<im_patch> + <patch_end>
    //      + <im_start> + 169*<im_patch> + <im_end>) + 30.
    const want_len: usize = 3 + (1 + 169 + 1) + (2 * (1 + 81 + 1) + 1 + (1 + 169 + 1));
    try std.testing.expectEqual(want_len, ids.len);
    try std.testing.expectEqual(@as(usize, 169 + 81 + 81 + 169), std.mem.count(u32, ids, &.{img_tok}));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u32, ids, &.{128000}));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u32, ids, &.{128002}));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u32, ids, &.{128003}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{128004}));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u32, ids, &.{128005}));

    // 4 deferred tiles (overview0, crop1_0, crop1_1, overview1) and 4 prefix-cache spans.
    const def = ready.deferred orelse return error.MissingDeferred;
    try std.testing.expectEqual(@as(usize, 4), def.images.len);
    try std.testing.expectEqual(@as(usize, 4), def.blocks.len);
    try std.testing.expectEqual(@as(usize, 4), ready.chain.len);
    try std.testing.expectEqual(@as(usize, 3), ready.owned_tiles.len);

    const want_grids = [_]u32{ 52, 36, 36, 52 };
    const want_rows = [_]usize{ 169, 81, 81, 169 };
    for (def.images, def.blocks, ready.chain, want_grids, want_rows) |tile, blk, span, g, r| {
        try std.testing.expect(tile.undecoded);
        try std.testing.expectEqual(g, tile.grid_h);
        try std.testing.expectEqual(g, tile.grid_w);
        try std.testing.expectEqual(r, blk.rows);
        try std.testing.expectEqual(r, span.len);
        const decoded = decodeEncodedImage(a, tile.pixels, &cfg) orelse return error.TileDecodeFailed;
        defer a.free(decoded.pixels);
        try std.testing.expectEqual(g, decoded.grid_h);
        try std.testing.expectEqual(g, decoded.grid_w);
        const side: usize = @as(usize, g) * 14;
        try std.testing.expectEqual(3 * side * side * @sizeOf(f32), decoded.pixels.len);
    }

    // 2. image_url.detail: "low" skips crops on a large 2048x1024 image (1 overview tile, 169 rows),
    //    while "high" and "auto" keep 4x2 = 8 crops + 1 overview (817 rows); invalid detail returns 400.
    {
        const big_url = try testPngUrl(a, 2048, 1024);
        defer a.free(big_url);
        for ([_]struct { detail_json: []const u8, want_tiles: usize, want_rows: usize, want_patches: usize }{
            .{ .detail_json = ",\"detail\":\"low\"", .want_tiles = 1, .want_rows = 169, .want_patches = 0 },
            .{ .detail_json = ",\"detail\":\"high\"", .want_tiles = 9, .want_rows = 8 * 81 + 169, .want_patches = 8 },
            .{ .detail_json = ",\"detail\":\"auto\"", .want_tiles = 9, .want_rows = 8 * 81 + 169, .want_patches = 8 },
            .{ .detail_json = "", .want_tiles = 9, .want_rows = 8 * 81 + 169, .want_patches = 8 },
        }) |c| {
            const req_body = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"{s}}}}}]}}]}}", .{ big_url, c.detail_json });
            defer a.free(req_body);
            const dp = try request_parse.parseSpelled(a, req_body);
            defer dp.deinit();
            var dw = WireMessages.init(a);
            defer dw.deinit();
            try readOpenAiMessages(&dw, dp.value.object.get("messages").?.array.items, vp);
            try std.testing.expect(dw.media.refusal() == null);
            var dids = try a.dupe(u32, &.{ 10, img_tok, 20 });
            defer a.free(dids);
            var dready = switch (try prepareRequestMedia(a, &entry, dw.messages.items, &dids, 1 << 20)) {
                .ready => |r| r,
                .refused => return error.UnexpectedDetailRefusal,
            };
            defer dready.deinit(a);
            try std.testing.expectEqual(c.want_tiles, dready.deferred.?.images.len);
            try std.testing.expectEqual(c.want_rows, std.mem.count(u32, dids, &.{img_tok}));
            try std.testing.expectEqual(c.want_patches, std.mem.count(u32, dids, &.{128003}));
        }

        // Invalid detail values (unknown string and non-string) return HTTP 400 MediaFault.
        for ([_][]const u8{ "\"medium\"", "\"ultra\"", "123", "true" }) |bad_val| {
            const bad_body = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\",\"detail\":{s}}}}}]}}]}}", .{ test_png_0, bad_val });
            defer a.free(bad_body);
            const bp = try request_parse.parseSpelled(a, bad_body);
            defer bp.deinit();
            var bw = WireMessages.init(a);
            defer bw.deinit();
            try readOpenAiMessages(&bw, bp.value.object.get("messages").?.array.items, vp);
            const fault = bw.media.refusal() orelse return error.ExpectedInvalidDetailRefusal;
            try std.testing.expectEqual(@as(u16, 400), fault.code());
            try std.testing.expect(!fault.server_error);
            try std.testing.expect(std.mem.indexOf(u8, fault.text(), "image_url.detail") != null);
        }
    }

    // 3. Corrupt multi-crop image fails cleanly naming the user's 1-based image index ("image 2").
    var bad_imgs = [_]chat_mod.ImageData{
        wire.messages.items[0].images.?[0],
        .{ .pixels = "not a png", .width = 33, .height = 57, .grid_h = 52, .grid_w = 52, .undecoded = true },
    };
    const bad_msgs = [_]chat_mod.Message{.{ .role = "user", .content = "vs", .images = &bad_imgs }};
    var bad_ids = try a.dupe(u32, &.{ 10, img_tok, 20, img_tok, 30 });
    defer a.free(bad_ids);
    switch (try prepareRequestMedia(a, &entry, &bad_msgs, &bad_ids, 1 << 20)) {
        .ready => |r| {
            var tmp = r;
            tmp.deinit(a);
            return error.ExpectedBadImageRefusal;
        },
        .refused => |fault| {
            try std.testing.expect(std.mem.indexOf(u8, fault.text(), "image 2 could not be decoded") != null);
        },
    }
}

test "Step-5 video_url: frames array and inline AVFoundation MP4 expand, bill, and enforce SSRF/caps" {
    const a = std.testing.allocator;
    var cfg = arch_media.testConfig("step5_vl") orelse return;
    const vp = visionPreprocFromConfig(&cfg);
    try std.testing.expect(arch_media.hasVideo(vp));

    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    for ([_]struct { []const u8, u32 }{
        .{ "<im_start>", 128000 },
        .{ "<im_patch>", 128001 },
        .{ "<im_end>", 128002 },
        .{ "<patch_start>", 128003 },
        .{ "<patch_newline>", 128004 },
        .{ "<patch_end>", 128005 },
    }) |sp| {
        const key = try a.dupe(u8, sp[0]);
        errdefer a.free(key);
        try tok.special_tokens.ensureUnusedCapacity(1);
        tok.special_tokens.putAssumeCapacity(key, sp[1]);
    }
    var entry = model_registry_mod.LoadedModel{
        .allocator = a,
        .id = "step5",
        .path = "",
        .bytes_on_disk = 0,
        .arch_hint = .static("step5_vl"),
        .config = &cfg,
        .weights = null,
        .handle = null,
        .tokenizer = &tok,
        .chat_config = null,
        .vision_encoder = @ptrFromInt(0x1000),
        .drafter_path = "",
        .drafter_block_size = 0,
        .prefix_cache = null,
        .refcount = std.atomic.Value(u32).init(0),
        .last_used_ns = 0,
        .bytes_resident = 0,
        .state = .ready,
        .error_name = null,
    };
    const img_tok = cfg.image_token_id;

    // 1. Interleaved image + video_url.frames (2 frames) on Step-5: shared <im_patch> placeholder expands in prompt order.
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" ++ test_png_0 ++ "\"}}," ++
            "{\"type\":\"text\",\"text\":\"then\"}," ++
            "{\"type\":\"video_url\",\"video_url\":{\"fps\":2,\"frames\":[\"" ++ test_png_0 ++ "\",\"" ++ test_png_1 ++ "\"]}}" ++
            "]}]}";
        const parsed = try request_parse.parseSpelled(a, body);
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, vp);
        try std.testing.expect(wire.media.refusal() == null);
        try std.testing.expectEqual(@as(usize, 1), wire.messages.items[0].images.?.len);
        try std.testing.expectEqual(@as(usize, 1), wire.messages.items[0].videos.?.len);
        try std.testing.expectEqual(@as(u32, 2), wire.messages.items[0].videos.?[0].grid_t);

        var raw_ids = [_]u32{ 10, img_tok, 20, img_tok, 30 };
        {
            var flat = try flattenMedia(a, wire.messages.items);
            defer flat.deinit(a);
            var placed = switch (try placeRequestMedia(a, &entry, wire.messages.items, flat, &raw_ids)) {
                .placed => |pl| pl,
                .refused => return error.UnexpectedVideoRefusal,
            };
            defer placed.deinit(a);
            try std.testing.expectEqual(@as(usize, 2), placed.items.len);
            try std.testing.expectEqual(@as(usize, 169), placed.items[0].rows);
            try std.testing.expectEqual(@as(usize, 169), placed.items[0].token_len);
            try std.testing.expectEqual(@as(usize, 2 * 169), placed.items[1].rows);
            try std.testing.expectEqual(@as(usize, 2 * (1 + 169 + 1)), placed.items[1].token_len);
        }

        var ids = try a.dupe(u32, &raw_ids);
        defer a.free(ids);
        var ready = switch (try prepareRequestMedia(a, &entry, wire.messages.items, &ids, 1 << 20)) {
            .ready => |r| r,
            .refused => return error.UnexpectedVideoRefusal,
        };
        defer ready.deinit(a);

        // 1 image (169 rows) + 2 video frames (2 * 169 rows) = 507 <im_patch>, 3 <im_start>/<im_end>, 0 <patch_start>.
        try std.testing.expectEqual(@as(usize, 3 + 3 * (1 + 169 + 1)), ids.len);
        try std.testing.expectEqual(@as(usize, 3 * 169), std.mem.count(u32, ids, &.{img_tok}));
        try std.testing.expectEqual(@as(usize, 3), std.mem.count(u32, ids, &.{128000}));
        try std.testing.expectEqual(@as(usize, 3), std.mem.count(u32, ids, &.{128002}));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{128003}));

        const def = ready.deferred.?;
        try std.testing.expectEqual(@as(usize, 1), def.images.len);
        try std.testing.expectEqual(@as(usize, 1), def.videos.len);
        try std.testing.expectEqual(@as(usize, 2), def.blocks.len);
        try std.testing.expectEqual(chat_mod.MediaPart.Kind.image, def.blocks[0].kind);
        try std.testing.expectEqual(@as(usize, 169), def.blocks[0].rows);
        try std.testing.expectEqual(chat_mod.MediaPart.Kind.video, def.blocks[1].kind);
        try std.testing.expectEqual(@as(usize, 2 * 169), def.blocks[1].rows);

        // Accurate visionEncodeBill and towerFitFault before GPU encode.
        const bill = visionEncodeBill(&cfg, def.images, def.videos, 3 * 169);
        const frame_bytes: u64 = 3 * 728 * 728 * 4;
        try std.testing.expectEqual(@as(u64, 52 * 52), bill.largest_group_patches);
        try std.testing.expect(bill.bytes >= 3 * frame_bytes + 3 * 169 * 4096 * 2);
        try std.testing.expect(towerFitFault(&cfg, def.images, def.videos, 3 * 169, bill.bytes) == null);
        try std.testing.expect(towerFitFault(&cfg, def.images, def.videos, 3 * 169, bill.bytes - 1) != null);
    }

    // 2. Inline data:video/mp4;base64,... extracted via native macOS AVFoundation (3-frame RGB 1.5s MP4 at fps=2 -> 3 frames).
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":[" ++
            "{\"type\":\"video_url\",\"video_url\":{\"url\":\"" ++ test_mp4_rgb_3f ++ "\",\"fps\":2}}," ++
            "{\"type\":\"text\",\"text\":\"describe\"}" ++
            "]}]}";
        const parsed = try request_parse.parseSpelled(a, body);
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, vp);
        try std.testing.expect(wire.media.refusal() == null);
        const vid = wire.messages.items[0].videos.?[0];
        try std.testing.expectEqual(@as(u32, 3), vid.grid_t);
        try std.testing.expectEqual(@as(u32, 52), vid.grid_h);
        try std.testing.expectEqual(@as(u32, 52), vid.grid_w);
        const frame_bytes: usize = 3 * 728 * 728 * @sizeOf(f32);
        try std.testing.expectEqual(3 * frame_bytes, vid.pixels.len);
        // Verify distinct RGB frames (frame 0 red-dominant, frame 1 green-dominant, frame 2 blue-dominant).
        const plane: usize = 728 * 728;
        const f0 = std.mem.bytesAsSlice(f32, vid.pixels[0..frame_bytes]);
        const f1 = std.mem.bytesAsSlice(f32, vid.pixels[frame_bytes .. 2 * frame_bytes]);
        const f2 = std.mem.bytesAsSlice(f32, vid.pixels[2 * frame_bytes .. 3 * frame_bytes]);
        const mid: usize = 364 * 728 + 364;
        try std.testing.expect(f0[0 * plane + mid] > f0[1 * plane + mid] and f0[0 * plane + mid] > f0[2 * plane + mid]);
        try std.testing.expect(f1[1 * plane + mid] > f1[0 * plane + mid] and f1[1 * plane + mid] > f1[2 * plane + mid]);
        try std.testing.expect(f2[2 * plane + mid] > f2[0 * plane + mid] and f2[2 * plane + mid] > f2[1 * plane + mid]);

        var ids = try a.dupe(u32, &.{ 10, img_tok, 20 });
        defer a.free(ids);
        var ready = switch (try prepareRequestMedia(a, &entry, wire.messages.items, &ids, 1 << 20)) {
            .ready => |r| r,
            .refused => return error.UnexpectedMp4Refusal,
        };
        defer ready.deinit(a);
        try std.testing.expectEqual(@as(usize, 2 + 3 * (1 + 169 + 1)), ids.len);
        try std.testing.expectEqual(@as(usize, 3 * 169), std.mem.count(u32, ids, &.{img_tok}));
        try std.testing.expectEqual(@as(usize, 3), std.mem.count(u32, ids, &.{128000}));
        try std.testing.expectEqual(@as(usize, 3), std.mem.count(u32, ids, &.{128002}));
    }

    // 3. SSRF / no-remote-fetch, MIME allowlist, corrupt payload, and unsupported-model refusals all return HTTP 400.
    const bad_cases = [_]struct { url: []const u8, needle: []const u8 }{
        .{ .url = "http://169.254.169.254/latest/meta-data", .needle = "remote URLs are not fetched" },
        .{ .url = "https://example.invalid/clip.mp4", .needle = "remote URLs are not fetched" },
        .{ .url = "data:video/mp4,notbase64", .needle = "not base64" },
        .{ .url = "data:video/webm;base64,AAAA", .needle = "unsupported video MIME type" },
        .{ .url = "data:video/mp4;base64,not-valid-mp4-bytes!", .needle = "base64" },
        .{ .url = "data:video/mp4;base64,AAAAAAAA", .needle = "not a readable MP4" },
    };
    for (bad_cases) |c| {
        const body = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"url\":\"{s}\"}}}}]}}]}}", .{c.url});
        defer a.free(body);
        const parsed = try request_parse.parseSpelled(a, body);
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, vp);
        const fault = wire.media.refusal() orelse return error.ExpectedVideoRefusal;
        try std.testing.expectEqual(@as(u16, 400), fault.code());
        try std.testing.expect(!fault.server_error);
        try std.testing.expect(std.mem.indexOf(u8, fault.text(), c.needle) != null);
    }

    // 4. H-01 video container gate floor: even tiny compressed containers charge >= 256 MiB (<= 2 concurrent under 512 MiB).
    try std.testing.expectEqual(MIN_VIDEO_CONTAINER_GATE_BYTES, videoContainerGateBytes(1024));
    try std.testing.expectEqual(MIN_VIDEO_CONTAINER_GATE_BYTES, videoContainerGateBytes(50 * 1024));
    try std.testing.expectEqual(MAX_CONCURRENT_DECODE_BYTES, videoContainerGateBytes(MAX_VIDEO_CONTAINER_BYTES));

    // 5. Models without video (e.g. DeepSeek-V4.1) still refuse video_url.url by name.
    if (testVp("deepseek_v41")) |dsv_vp| {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"" ++ test_mp4_rgb_3f ++ "\"}}]}]}";
        const parsed = try request_parse.parseSpelled(a, body);
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, dsv_vp);
        const fault = wire.media.refusal() orelse return error.ExpectedUnsupportedVideoRefusal;
        try std.testing.expectEqualStrings("messages[0]: video_url is not supported by this model", fault.text());
    }
}

test "H3-01/H3-03/H3-06: video container working-set bound, extraction deadline clamp, and empty-frames url fallback" {
    const a = std.testing.allocator;
    const vp = testVp("step5") orelse return error.SkipZigTest;

    // H3-01: For every container size and frame resolution, peak transient working set (total_rgb + scratch_rgba)
    // stays strictly <= gate_bytes <= MAX_CONCURRENT_DECODE_BYTES, while Step-5 728px, 1080p, and 4K remain usable.
    const container_lens = [_]usize{ 1024, 50 * 1024, 64 * 1024 * 1024, 96 * 1024 * 1024, MAX_VIDEO_CONTAINER_BYTES };
    const frame_areas = [_]u64{
        728 * 728, // Step-5 downscaled
        1920 * 1080, // 1080p native (qwen4/glm5)
        3840 * 2160, // 4K native (qwen4/glm5)
        7680 * 4320, // 8K native (qwen4/glm5)
        MAX_IMAGE_PIXELS, // 64 MiPx upper bound
    };
    for (container_lens) |clen| {
        const gate_bytes = videoContainerGateBytes(clen);
        const max_total_px = videoContainerMaxTotalPixels(gate_bytes);
        try std.testing.expect(gate_bytes >= MIN_VIDEO_CONTAINER_GATE_BYTES);
        try std.testing.expect(gate_bytes <= MAX_CONCURRENT_DECODE_BYTES);
        for (frame_areas) |px| {
            if (px > max_total_px or px > gate_bytes / 7) continue;
            const cap_by_px = max_total_px / px;
            const cap_by_ws = (gate_bytes - px * 4) / (px * 3);
            const target: u64 = @min(@as(u64, MAX_VIDEO_FRAMES), @min(cap_by_px, cap_by_ws));
            try std.testing.expect(target >= 1);
            const peak_working_set = px * 3 * target + px * 4;
            try std.testing.expect(peak_working_set <= gate_bytes);
            try std.testing.expect(peak_working_set <= MAX_CONCURRENT_DECODE_BYTES);
        }
    }
    // Verify 1080p fits >= 32 default frames and 4K fits multiple frames at the 256 MiB floor.
    {
        const floor = videoContainerGateBytes(1024);
        const f1080: u64 = 1920 * 1080;
        const f4k: u64 = 3840 * 2160;
        try std.testing.expect((floor - f1080 * 4) / (f1080 * 3) >= DEFAULT_VIDEO_CONTAINER_MAX_FRAMES);
        try std.testing.expect((floor - f4k * 4) / (f4k * 3) >= 8);
    }

    // Exercise the real C/AVFoundation working-set bound on the 3-frame test MP4.
    {
        const comma = std.mem.indexOfScalar(u8, test_mp4_rgb_3f, ',').?;
        const b64 = test_mp4_rgb_3f[comma + 1 ..];
        const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
        const mp4 = try a.alloc(u8, dec_len);
        defer a.free(mp4);
        try std.base64.standard.Decoder.decode(mp4, b64);

        // First extract with full gate to learn exact frame pixel count.
        var full: SushiVideoFrames = .{};
        const gate_bytes = videoContainerGateBytes(mp4.len);
        const rc_full = sushi_extract_video_frames(
            mp4.ptr,
            mp4.len,
            ".mp4",
            2.0,
            32,
            DEFAULT_VIDEO_CONTAINER_MAX_FRAMES,
            0,
            MAX_IMAGE_EDGE,
            MAX_IMAGE_PIXELS,
            videoContainerMaxTotalPixels(gate_bytes),
            gate_bytes,
            VIDEO_EXTRACT_DEADLINE_MS,
            &full,
        );
        defer sushi_free_video_frames(&full);
        try std.testing.expectEqual(SUSHI_VIDEO_OK, rc_full);
        try std.testing.expectEqual(@as(u32, 3), full.count);
        const px: u64 = @as(u64, full.width) * @as(u64, full.height);
        try std.testing.expect(px * 3 * full.count + px * 4 <= gate_bytes);

        // Tight working set fitting exactly 1 frame (3*px + 4*px = 7*px) caps extracted count to 1.
        var one: SushiVideoFrames = .{};
        const one_ws: u64 = px * 7;
        const rc_one = sushi_extract_video_frames(
            mp4.ptr,
            mp4.len,
            ".mp4",
            2.0,
            32,
            DEFAULT_VIDEO_CONTAINER_MAX_FRAMES,
            0,
            MAX_IMAGE_EDGE,
            MAX_IMAGE_PIXELS,
            MAX_VIDEO_SOURCE_PIXELS,
            one_ws,
            VIDEO_EXTRACT_DEADLINE_MS,
            &one,
        );
        defer sushi_free_video_frames(&one);
        try std.testing.expectEqual(SUSHI_VIDEO_OK, rc_one);
        try std.testing.expectEqual(@as(u32, 1), one.count);
        try std.testing.expect(px * 3 * one.count + px * 4 <= one_ws);

        // Working set smaller than 1 frame (7*px - 1) is rejected before allocating buffers.
        var too_small: SushiVideoFrames = .{};
        const rc_small = sushi_extract_video_frames(
            mp4.ptr,
            mp4.len,
            ".mp4",
            2.0,
            32,
            DEFAULT_VIDEO_CONTAINER_MAX_FRAMES,
            0,
            MAX_IMAGE_EDGE,
            MAX_IMAGE_PIXELS,
            MAX_VIDEO_SOURCE_PIXELS,
            one_ws - 1,
            VIDEO_EXTRACT_DEADLINE_MS,
            &too_small,
        );
        defer sushi_free_video_frames(&too_small);
        try std.testing.expectEqual(SUSHI_VIDEO_ERR_PIXEL_BUDGET, rc_small);
    }

    // H3-03: Monotonic extraction deadline clamping caps each per-frame wait and aborts cleanly at expiry.
    try std.testing.expectEqual(@as(i64, 10_000), sushi_video_clamp_timeout_ms(60_000, 10_000, 10_000));
    try std.testing.expectEqual(@as(i64, 3_500), sushi_video_clamp_timeout_ms(60_000, 56_500, 10_000));
    try std.testing.expectEqual(@as(i64, 1), sushi_video_clamp_timeout_ms(60_000, 59_999, 10_000));
    try std.testing.expectEqual(@as(i64, 0), sushi_video_clamp_timeout_ms(60_000, 60_000, 10_000));
    try std.testing.expectEqual(@as(i64, 0), sushi_video_clamp_timeout_ms(60_000, 65_000, 10_000));
    try std.testing.expectEqual(@as(i64, 0), sushi_video_clamp_timeout_ms(60_000, 10_000, 0));

    // H3-06: Empty or non-string `frames` array falls back to sibling `url` instead of dropping the container.
    for ([_][]const u8{
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[],\"url\":\"" ++ test_mp4_rgb_3f ++ "\",\"fps\":2}}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[null,123],\"url\":\"" ++ test_mp4_rgb_3f ++ "\",\"fps\":2}}]}]}",
    }) |body| {
        const parsed = try request_parse.parseSpelled(a, body);
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, vp);
        try std.testing.expect(wire.media.refusal() == null);
        try std.testing.expectEqual(@as(usize, 1), wire.messages.items[0].videos.?.len);
        try std.testing.expectEqual(@as(u32, 3), wire.messages.items[0].videos.?[0].grid_t);
    }
    // Non-empty `frames` array still takes precedence over sibling `url`.
    {
        const body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[\"" ++ test_png_0 ++ "\"],\"url\":\"" ++ test_mp4_rgb_3f ++ "\",\"fps\":2}}]}]}";
        const parsed = try request_parse.parseSpelled(a, body);
        defer parsed.deinit();
        var wire = WireMessages.init(a);
        defer wire.deinit();
        try readOpenAiMessages(&wire, parsed.value.object.get("messages").?.array.items, vp);
        try std.testing.expect(wire.media.refusal() == null);
        try std.testing.expectEqual(@as(usize, 1), wire.messages.items[0].videos.?.len);
        try std.testing.expectEqual(@as(u32, 1), wire.messages.items[0].videos.?[0].grid_t);
    }
}

test "R3A-02: image and video pixel decoders do not alignCast 1-byte-aligned buffers" {
    const test_png_1x1 =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    const OddU8Allocator = struct {
        backing: std.mem.Allocator,
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }
        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (alignment == .@"1") {
                const raw = self.backing.rawAlloc(len + 1, .@"1", ret_addr) orelse return null;
                return raw + 1;
            }
            return self.backing.rawAlloc(len, alignment, ret_addr);
        }
        fn resize(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) bool {
            return false;
        }
        fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
            return null;
        }
        fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (alignment == .@"1") {
                const base: [*]u8 = memory.ptr - 1;
                self.backing.rawFree(base[0 .. memory.len + 1], .@"1", ret_addr);
                return;
            }
            self.backing.rawFree(memory, alignment, ret_addr);
        }
    };

    // Patch-grid image decode with shifted FixedBufferAllocator.
    {
        const backing = try std.testing.allocator.alloc(u8, 16 * 1024 * 1024);
        defer std.testing.allocator.free(backing);
        var fba = std.heap.FixedBufferAllocator.init(backing);
        const a = fba.allocator();
        _ = try a.alloc(u8, 1);
        const vp: chat_mod.VisionPreproc = .{ .mode = arch_media.modeNamed("qwen") orelse .none, .patch = 16, .merge = 2, .tps = 2 };
        if (!arch_media.servesMode(vp.mode)) return error.SkipZigTest;
        const img = parseImageUrlContent(a, test_png_1x1, vp) orelse return error.DecodeFailed;
        try std.testing.expect(img.width > 0 and img.height > 0);
    }

    // Qwen image decode with odd-address 1-byte-aligned allocator.
    {
        var odd = OddU8Allocator{ .backing = std.testing.allocator };
        const a = odd.allocator();
        const vp: chat_mod.VisionPreproc = .{ .mode = .qwen, .patch = 16, .merge = 2, .tps = 2 };
        const img = parseImageUrlContent(a, test_png_1x1, vp) orelse return error.DecodeFailed;
        defer a.free(img.pixels);
        try std.testing.expect(img.width > 0 and img.height > 0);
    }

    // Video frame URL decode (`decodeVideoUrlContentChecked`) with shifted FixedBufferAllocator.
    {
        const backing = try std.testing.allocator.alloc(u8, 4 * 1024 * 1024);
        defer std.testing.allocator.free(backing);
        var fba = std.heap.FixedBufferAllocator.init(backing);
        const a = fba.allocator();
        _ = try a.alloc(u8, 1);
        var list = std.ArrayList(chat_mod.VideoData).empty;
        const frames = [_][]const u8{ test_png_1x1, test_png_1x1 };
        const vp: chat_mod.VisionPreproc = .{ .mode = .qwen, .patch = 16, .merge = 2, .tps = 2 };
        try std.testing.expect(appendVideoUrlContent(a, &list, &frames, vp));
        try std.testing.expectEqual(@as(usize, 1), list.items.len);
    }

    // Raw RGB frame normalization (`normalizeRgbFramesToVideo`) with odd-address 1-byte-aligned allocator.
    {
        var odd = OddU8Allocator{ .backing = std.testing.allocator };
        const a = odd.allocator();
        const rgb: [2 * 2 * 2 * 3]u8 = @splat(128);
        const vp: chat_mod.VisionPreproc = .{ .mode = .qwen, .patch = 16, .merge = 2, .tps = 2 };
        const out = normalizeRgbFramesToVideo(a, &rgb, 2, 2, 2, vp, MAX_VIDEO_OUTPUT_PIXELS);
        switch (out) {
            .ok => |res| {
                defer a.free(res.video.pixels);
                try std.testing.expect(res.video.pixels.len > 0);
            },
            else => return error.DecodeFailed,
        }
    }
}

test "R3A-07: x-mlx-pixels is refused whatever its byte length" {
    const a = std.testing.allocator;
    const vp: chat_mod.VisionPreproc = .{ .mode = arch_media.modeNamed("qwen") orelse .none };
    if (!arch_media.servesMode(vp.mode)) return error.SkipZigTest;

    // 13 bytes = 3 f32 values (1x1x3 CHW) + 1 trailing corrupt byte -> rejected.
    {
        const raw: [13]u8 = @splat(0);
        const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(raw.len));
        defer a.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, &raw);
        const url = try std.fmt.allocPrint(a, "data:image/x-mlx-pixels;base64,{s}", .{b64});
        defer a.free(url);
        const got = parseImageUrlContent(a, url, vp);
        defer if (got) |img| a.free(img.pixels);
        try std.testing.expect(got == null);
    }

    // Exact 12 bytes (1x1x3 f32 CHW) -> still rejected: the format is retired and
    // carries no patch grid, so no served processor can take it.
    {
        const raw: [12]u8 = @splat(0);
        const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(raw.len));
        defer a.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, &raw);
        const url = try std.fmt.allocPrint(a, "data:image/x-mlx-pixels;base64,{s}", .{b64});
        defer a.free(url);
        const got = parseImageUrlContent(a, url, vp);
        defer if (got) |img| a.free(img.pixels);
        try std.testing.expect(got == null);
    }
}

test "isBase64PayloadValid vectorized parity across lengths, lanes, and boundary bytes" {
    const a = std.testing.allocator;
    const scalarRef = struct {
        fn ok(b64: []const u8) bool {
            for (b64) |c| {
                if (!std.ascii.isAlphanumeric(c) and c != '+' and c != '/' and c != '=') return false;
            }
            return true;
        }
    }.ok;

    // 1. Exhaustive single-byte parity for all 256 byte values in scalar tail, 16-byte lane, and 64-byte lane.
    for (0..256) |byte_val| {
        const b: u8 = @intCast(byte_val);
        const want = scalarRef(&.{b});
        try std.testing.expectEqual(want, isBase64PayloadValid(&.{b}));

        var buf16: [16]u8 = @splat('A');
        buf16[0] = b;
        try std.testing.expectEqual(want, isBase64PayloadValid(&buf16));
        buf16[0] = 'A';
        buf16[15] = b;
        try std.testing.expectEqual(want, isBase64PayloadValid(&buf16));

        var buf64: [64]u8 = @splat('z');
        buf64[63] = b;
        try std.testing.expectEqual(want, isBase64PayloadValid(&buf64));
    }

    // 2. All valid alphabet characters across lengths exercising empty, scalar-only, 16B, 64B, and mixed tails.
    const valid_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=";
    const lengths = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65, 127, 128, 257 };
    for (lengths) |len| {
        const buf = try a.alloc(u8, len);
        defer a.free(buf);
        for (buf, 0..) |*dst, idx| dst.* = valid_alphabet[idx % valid_alphabet.len];
        try std.testing.expect(isBase64PayloadValid(buf));
        try std.testing.expectEqual(scalarRef(buf), isBase64PayloadValid(buf));
    }

    // 3. Invalid boundary bytes placed at every lane offset 0..15 (especially lane 15), 64B body, and scalar tail.
    const invalid_bytes = [_]u8{ 0x00, ' ', '*', ',', '-', '.', ':', '@', '[', '`', '{', 0x7F, 0x80, 0xFF };
    for (invalid_bytes) |bad| {
        // Every lane 0..15 in an exact 16-byte buffer and in a 33-byte buffer (16B + 16B + 1B tail).
        for (0..16) |lane| {
            var b16: [16]u8 = @splat('Q');
            b16[lane] = bad;
            try std.testing.expect(!isBase64PayloadValid(&b16));

            var b33: [33]u8 = @splat('9');
            b33[16 + lane] = bad;
            try std.testing.expect(!isBase64PayloadValid(&b33));
        }
        // Every chunk boundary inside a 64-byte unrolled iteration (lanes 0, 15, 16, 31, 32, 47, 48, 63).
        for ([_]usize{ 0, 15, 16, 31, 32, 47, 48, 63 }) |pos| {
            var b64: [64]u8 = @splat('+');
            b64[pos] = bad;
            try std.testing.expect(!isBase64PayloadValid(&b64));
        }
        // Tail positions across lengths with non-zero scalar remainders.
        for ([_]usize{ 1, 7, 15, 17, 31, 33, 65, 257 }) |len| {
            const buf = try a.alloc(u8, len);
            defer a.free(buf);
            @memset(buf, '/');
            buf[len - 1] = bad;
            try std.testing.expect(!isBase64PayloadValid(buf));
        }
    }

    // 4. End-to-end check through imageRejectReason and parseVideoDataUrl.
    try std.testing.expect(std.mem.indexOf(u8, imageRejectReason("data:image/png;base64,AAAAAAAAAAAAAAAA-"), "malformed") != null);
    try std.testing.expect(std.mem.indexOf(u8, imageRejectReason("data:image/png;base64,AAAAAAAAAAAAAAAA"), "readable") != null);
    switch (parseVideoDataUrl("data:video/mp4;base64,AAAAAAAAAAAAAAA!")) {
        .err => |msg| try std.testing.expect(std.mem.indexOf(u8, msg, "malformed") != null),
        .ok => return error.ExpectedMalformedVideoBase64,
    }
    switch (parseVideoDataUrl("data:video/mp4;base64,ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/==")) {
        .ok => |res| try std.testing.expectEqual(@as(usize, 66), res.b64.len),
        .err => return error.ExpectedValidVideoBase64,
    }
}

test {
    _ = arch_media;
}

/// Scalar reference for `compositeRgbaOntoWhite`, verbatim from the pre-vector
/// `.stb` arm of `decodeRgbOwned`.
fn scalarCompositeRgbaOntoWhite(rgb: []u8, rgba: []const u8, total_px: usize) void {
    for (0..total_px) |i| {
        const a = @as(u16, rgba[i * 4 + 3]);
        const inv_a = 255 - a;
        rgb[i * 3 + 0] = @intCast((a * @as(u16, rgba[i * 4 + 0]) + inv_a * 255) / 255);
        rgb[i * 3 + 1] = @intCast((a * @as(u16, rgba[i * 4 + 1]) + inv_a * 255) / 255);
        rgb[i * 3 + 2] = @intCast((a * @as(u16, rgba[i * 4 + 2]) + inv_a * 255) / 255);
    }
}

test "compositeRgbaOntoWhite matches the scalar composite at every edge length and alpha corner" {
    const a = std.testing.allocator;
    const lens = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 255, 1024 };
    for (lens) |n| {
        const rgba = try a.alloc(u8, n * 4);
        defer a.free(rgba);
        const want = try a.alloc(u8, n * 3);
        defer a.free(want);
        const got = try a.alloc(u8, n * 3);
        defer a.free(got);
        // Adversarial pixels: every alpha corner (0, 1, 128, 254, 255) against
        // every channel corner (0, 1, 127, 128, 254, 255) plus a rolling mix.
        for (rgba, 0..) |*p, idx| {
            const px = idx / 4;
            const c = idx % 4;
            p.* = switch (c) {
                3 => switch (px % 5) {
                    0 => 0,
                    1 => 255,
                    2 => 128,
                    3 => 1,
                    else => 254,
                },
                else => switch ((px + c) % 7) {
                    0 => 0,
                    1 => 255,
                    2 => 1,
                    3 => 254,
                    4 => 128,
                    5 => 127,
                    else => @truncate(px *% 37 +% c *% 91),
                },
            };
        }
        scalarCompositeRgbaOntoWhite(want, rgba, n);
        compositeRgbaOntoWhite(got, rgba, n);
        try std.testing.expectEqualSlices(u8, want, got);
    }
}

test "compositeRgbaOntoWhite is opaque passthrough at alpha 255 and pure white at alpha 0" {
    const a = std.testing.allocator;
    const n = 33; // one full block plus a scalar tail
    const rgba = try a.alloc(u8, n * 4);
    defer a.free(rgba);
    const got = try a.alloc(u8, n * 3);
    defer a.free(got);
    for (0..n) |i| {
        rgba[i * 4 + 0] = @truncate(i *% 7);
        rgba[i * 4 + 1] = @truncate(i *% 11);
        rgba[i * 4 + 2] = @truncate(i *% 13);
        rgba[i * 4 + 3] = 255;
    }
    compositeRgbaOntoWhite(got, rgba, n);
    for (0..n) |i| {
        try std.testing.expectEqual(rgba[i * 4 + 0], got[i * 3 + 0]);
        try std.testing.expectEqual(rgba[i * 4 + 1], got[i * 3 + 1]);
        try std.testing.expectEqual(rgba[i * 4 + 2], got[i * 3 + 2]);
    }
    for (0..n) |i| rgba[i * 4 + 3] = 0;
    compositeRgbaOntoWhite(got, rgba, n);
    for (got) |v| try std.testing.expectEqual(@as(u8, 255), v);
}

test "div255 is the exact u16 quotient over the composite's whole numerator range" {
    // The composite's numerator is a*c + (255-a)*255 <= 255*255 = 65025, so the
    // shift-add identity only has to hold there (it is 257 vs 256 at 65535).
    var x: u32 = 0;
    while (x <= 65025) : (x += 1) {
        try std.testing.expectEqual(@as(u16, @intCast(x / 255)), div255(@intCast(x)));
    }
}

test "countMediaPlaceholders matches the scalar count at every edge length and mix" {
    const a = std.testing.allocator;
    var config = model_mod.ModelConfig{};
    config.image_token_id = 248056;
    config.video_token_id = 248057;
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 255, 1024 }) |n| {
        for ([_]usize{ 0, 1, 2, 5, 17 }) |ph| {
            const ids = try a.alloc(u32, n);
            defer a.free(ids);
            for (ids, 0..) |*t, i| t.* = @truncate(i *% 7 +% 3);
            if (ph > 0 and n > 0) {
                var k: usize = 0;
                while (k < ph) : (k += 1) ids[(k * n) / ph] = if (k % 2 == 0) config.image_token_id else config.video_token_id;
            }
            var want_images: usize = 0;
            var want_videos: usize = 0;
            for (ids) |t| {
                if (config.image_token_id > 0 and t == config.image_token_id) want_images += 1;
                if (config.video_token_id > 0 and t == config.video_token_id) want_videos += 1;
            }
            const got = countMediaPlaceholders(ids, &config);
            try std.testing.expectEqual(want_images, got.images);
            try std.testing.expectEqual(want_videos, got.videos);
        }
    }
}

test "countMediaPlaceholders counts nothing for a tower that names no placeholder id" {
    const a = std.testing.allocator;
    var config = model_mod.ModelConfig{};
    config.image_token_id = 0;
    config.video_token_id = 0;
    const ids = try a.alloc(u32, 40);
    defer a.free(ids);
    @memset(ids, 0);
    const got = countMediaPlaceholders(ids, &config);
    try std.testing.expectEqual(@as(usize, 0), got.images);
    try std.testing.expectEqual(@as(usize, 0), got.videos);
}

test "countMediaPlaceholders counts a shared image/video id on both axes and every lane" {
    const a = std.testing.allocator;
    // A tower that names one id for both modalities (shared placeholder): each
    // match counts once on each axis, so a full 16-lane block of matches is 16/16.
    var config = model_mod.ModelConfig{};
    config.image_token_id = 9;
    config.video_token_id = 9;
    const ids = try a.alloc(u32, 32);
    defer a.free(ids);
    @memset(ids, 9);
    const got = countMediaPlaceholders(ids, &config);
    try std.testing.expectEqual(@as(usize, 32), got.images);
    try std.testing.expectEqual(@as(usize, 32), got.videos);

    // One full block of matches plus a scalar tail of non-matches.
    @memset(ids, 1);
    @memset(ids[0..16], 9);
    const one_block = countMediaPlaceholders(ids, &config);
    try std.testing.expectEqual(@as(usize, 16), one_block.images);
    try std.testing.expectEqual(@as(usize, 16), one_block.videos);
}

test "placeMedia copies placeholder-free runs in bulk and expands each placeholder" {
    var config = model_mod.ModelConfig{};
    config.qwen_vision = true;
    config.qv_merge = 2;
    config.image_token_id = 9;
    config.video_token_id = 8;
    // Text runs of every length around a lane, with one image placeholder each.
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127 }) |text_len| {
        const ids = try std.testing.allocator.alloc(u32, text_len * 2 + 1);
        defer std.testing.allocator.free(ids);
        for (ids[0..text_len]) |*t| t.* = 7;
        ids[text_len] = 9;
        for (ids[text_len + 1 ..]) |*t| t.* = 5;
        const images = [_]chat_mod.ImageData{testGridImage(4, 4, "a")};
        var placed = try placeMedia(std.testing.allocator, ids, &config, &images, &.{}, &.{}, null);
        defer placed.deinit(std.testing.allocator);
        try std.testing.expectEqual(text_len * 2 + 4, placed.ids.len);
        for (placed.ids[0..text_len]) |t| try std.testing.expectEqual(@as(u32, 7), t);
        for (placed.ids[text_len..][0..4]) |t| try std.testing.expectEqual(@as(u32, 9), t);
        for (placed.ids[text_len + 4 ..]) |t| try std.testing.expectEqual(@as(u32, 5), t);
        try std.testing.expectEqual(@as(usize, 1), placed.items.len);
        try std.testing.expectEqual(text_len, placed.items[0].start);
        try std.testing.expectEqual(@as(usize, 4), placed.items[0].rows);
        try std.testing.expectEqual(@as(usize, 4), placed.rows);
    }
}

test "placeMedia keeps a placeholder on the last id and back-to-back placeholders" {
    var config = model_mod.ModelConfig{};
    config.qwen_vision = true;
    config.qv_merge = 2;
    config.image_token_id = 9;
    config.video_token_id = 8;
    // 4x4 merges to 2x2 = 4 rows; 2x2 merges to 1x1 = 1 row. The row count is
    // the tower's, not a constant, so read it from `arch_media.imageRows`.
    const images = [_]chat_mod.ImageData{ testGridImage(4, 4, "a"), testGridImage(2, 2, "b") };
    // A placeholder at the very end, two adjacent ones with no text between, and
    // runs long enough to reach the 16-lane scan (at most one placeholder per
    // image in `images`). Filler is 10, never 8: 8 is `video_token_id` and this
    // test sends no videos.
    const cases = [_][]const u32{
        &.{ 1, 2, 9 },
        &.{ 9, 9 },
        &.{9},
        &.{ 1, 9, 9, 2 },
        // 16 ids: the scan consumes exactly one full lane, placeholder at lane 0.
        &.{ 9, 1, 2, 3, 4, 5, 6, 7, 10, 1, 2, 3, 4, 5, 6, 7 },
        // 17 ids: one full lane then a scalar tail, placeholder in the tail.
        &.{ 1, 2, 3, 4, 5, 6, 7, 10, 1, 2, 3, 4, 5, 6, 7, 10, 9 },
        // 32 ids: two full lanes, placeholder on the last lane.
        &.{ 1, 2, 3, 4, 5, 6, 7, 10, 1, 2, 3, 4, 5, 6, 7, 10, 1, 2, 3, 4, 5, 6, 7, 10, 1, 2, 3, 4, 5, 6, 7, 9 },
    };
    for (cases) |ids| {
        var placed = try placeMedia(std.testing.allocator, ids, &config, &images, &.{}, &.{}, null);
        defer placed.deinit(std.testing.allocator);
        var want = std.ArrayList(u32).empty;
        defer want.deinit(std.testing.allocator);
        var img_idx: usize = 0;
        for (ids) |t| {
            if (t == config.image_token_id) {
                const im = images[img_idx];
                img_idx += 1;
                const rows = arch_media.imageRows(&config, config.qv_merge, im.grid_h, im.grid_w);
                try want.appendNTimes(std.testing.allocator, t, rows);
            } else {
                try want.append(std.testing.allocator, t);
            }
        }
        try std.testing.expectEqualSlices(u32, want.items, placed.ids);
    }
}

/// Deterministic 32x16 sRGB baseline JPEG (902 bytes) for ImageIO unit tests.
const test_jpeg_32x16 =
    "\xff\xd8\xff\xe0\x00\x10\x4a\x46\x49\x46\x00\x01\x01\x00\x00\x48\x00\x48\x00\x00" ++
    "\xff\xe1\x00\x4c\x45\x78\x69\x66\x00\x00\x4d\x4d\x00\x2a\x00\x00\x00\x08\x00\x01" ++
    "\x87\x69\x00\x04\x00\x00\x00\x01\x00\x00\x00\x1a\x00\x00\x00\x00\x00\x03\xa0\x01" ++
    "\x00\x03\x00\x00\x00\x01\x00\x01\x00\x00\xa0\x02\x00\x04\x00\x00\x00\x01\x00\x00" ++
    "\x00\x20\xa0\x03\x00\x04\x00\x00\x00\x01\x00\x00\x00\x10\x00\x00\x00\x00\xff\xed" ++
    "\x00\x38\x50\x68\x6f\x74\x6f\x73\x68\x6f\x70\x20\x33\x2e\x30\x00\x38\x42\x49\x4d" ++
    "\x04\x04\x00\x00\x00\x00\x00\x00\x38\x42\x49\x4d\x04\x25\x00\x00\x00\x00\x00\x10" ++
    "\xd4\x1d\x8c\xd9\x8f\x00\xb2\x04\xe9\x80\x09\x98\xec\xf8\x42\x7e\xff\xc0\x00\x11" ++
    "\x08\x00\x10\x00\x20\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x1f\x00" ++
    "\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03" ++
    "\x04\x05\x06\x07\x08\x09\x0a\x0b\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04" ++
    "\x03\x05\x05\x04\x04\x00\x00\x01\x7d\x01\x02\x03\x00\x04\x11\x05\x12\x21\x31\x41" ++
    "\x06\x13\x51\x61\x07\x22\x71\x14\x32\x81\x91\xa1\x08\x23\x42\xb1\xc1\x15\x52\xd1" ++
    "\xf0\x24\x33\x62\x72\x82\x09\x0a\x16\x17\x18\x19\x1a\x25\x26\x27\x28\x29\x2a\x34" ++
    "\x35\x36\x37\x38\x39\x3a\x43\x44\x45\x46\x47\x48\x49\x4a\x53\x54\x55\x56\x57\x58" ++
    "\x59\x5a\x63\x64\x65\x66\x67\x68\x69\x6a\x73\x74\x75\x76\x77\x78\x79\x7a\x83\x84" ++
    "\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6" ++
    "\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8" ++
    "\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9" ++
    "\xea\xf1\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xff\xc4\x00\x1f\x01\x00\x03\x01\x01" ++
    "\x01\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07" ++
    "\x08\x09\x0a\x0b\xff\xc4\x00\xb5\x11\x00\x02\x01\x02\x04\x04\x03\x04\x07\x05\x04" ++
    "\x04\x00\x01\x02\x77\x00\x01\x02\x03\x11\x04\x05\x21\x31\x06\x12\x41\x51\x07\x61" ++
    "\x71\x13\x22\x32\x81\x08\x14\x42\x91\xa1\xb1\xc1\x09\x23\x33\x52\xf0\x15\x62\x72" ++
    "\xd1\x0a\x16\x24\x34\xe1\x25\xf1\x17\x18\x19\x1a\x26\x27\x28\x29\x2a\x35\x36\x37" ++
    "\x38\x39\x3a\x43\x44\x45\x46\x47\x48\x49\x4a\x53\x54\x55\x56\x57\x58\x59\x5a\x63" ++
    "\x64\x65\x66\x67\x68\x69\x6a\x73\x74\x75\x76\x77\x78\x79\x7a\x82\x83\x84\x85\x86" ++
    "\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8" ++
    "\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca" ++
    "\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9\xda\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf2\xf3" ++
    "\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xff\xdb\x00\x43\x00\x01\x01\x01\x01\x01\x01\x02\x01" ++
    "\x01\x02\x03\x02\x02\x02\x03\x04\x03\x03\x03\x03\x04\x06\x04\x04\x04\x04\x04\x06" ++
    "\x07\x06\x06\x06\x06\x06\x06\x07\x07\x07\x07\x07\x07\x07\x07\x08\x08\x08\x08\x08" ++
    "\x08\x09\x09\x09\x09\x09\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\xff\xdb\x00\x43" ++
    "\x01\x02\x02\x02\x03\x03\x03\x05\x03\x03\x05\x0b\x08\x06\x08\x0b\x0b\x0b\x0b\x0b" ++
    "\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b" ++
    "\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b" ++
    "\x0b\x0b\x0b\x0b\x0b\xff\xdd\x00\x04\x00\x02\xff\xda\x00\x0c\x03\x01\x00\x02\x11" ++
    "\x03\x11\x00\x3f\x00\xfe\x5a\xfc\x11\xfb\x24\xfd\xcf\xf4\x6f\xd3\xff\x00\xad\x5f" ++
    "\x5d\xf8\x2b\xf6\x4b\xce\xc0\x2d\xbf\x4a\xfd\xc0\xf0\x57\xec\x97\x9d\x80\x5b\x7e" ++
    "\x95\xf5\xef\x82\x3f\x64\x9f\xb9\xfe\x8d\xfa\x7f\xf5\xab\xe3\x72\xae\x33\xdb\xde" ++
    "\x3f\x17\xf0\xf7\xe9\x03\xf0\x7e\xf7\xf1\x3f\x0f\xfc\x11\xfb\x24\xfd\xcf\xf4\x6f" ++
    "\xd3\xff\x00\xad\x5f\x60\x78\x23\xf6\x49\xfb\x9f\xe8\xdf\xa7\xff\x00\x5a\xbf\x70" ++
    "\x3c\x11\xfb\x24\xfd\xcf\xf4\x6f\xd3\xff\x00\xad\x5f\x5e\xf8\x2f\xf6\x4b\xc6\xc0" ++
    "\x2d\xbf\x4a\xfd\x2b\x2a\xe3\x3d\xbd\xe3\xfb\x9b\xc3\xef\xa4\x17\xc1\xfb\xdf\xc4" ++
    "\xff\xd9";

/// Same 32x16 JPEG with EXIF Orientation=6 (90 deg CW tag) to verify ImageIO keeps
/// raw unrotated sensor dimensions matching stb_image.
const test_jpeg_32x16_exif6 =
    "\xff\xd8\xff\xe0\x00\x10\x4a\x46\x49\x46\x00\x01\x01\x00\x00\x48\x00\x48\x00\x00" ++
    "\xff\xe1\x00\x58\x45\x78\x69\x66\x00\x00\x4d\x4d\x00\x2a\x00\x00\x00\x08\x00\x02" ++
    "\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00\x87\x69\x00\x04\x00\x00\x00\x01" ++
    "\x00\x00\x00\x26\x00\x00\x00\x00\x00\x03\xa0\x01\x00\x03\x00\x00\x00\x01\x00\x01" ++
    "\x00\x00\xa0\x02\x00\x04\x00\x00\x00\x01\x00\x00\x00\x20\xa0\x03\x00\x04\x00\x00" ++
    "\x00\x01\x00\x00\x00\x10\x00\x00\x00\x00\xff\xed\x00\x38\x50\x68\x6f\x74\x6f\x73" ++
    "\x68\x6f\x70\x20\x33\x2e\x30\x00\x38\x42\x49\x4d\x04\x04\x00\x00\x00\x00\x00\x00" ++
    "\x38\x42\x49\x4d\x04\x25\x00\x00\x00\x00\x00\x10\xd4\x1d\x8c\xd9\x8f\x00\xb2\x04" ++
    "\xe9\x80\x09\x98\xec\xf8\x42\x7e\xff\xc0\x00\x11\x08\x00\x10\x00\x20\x03\x01\x22" ++
    "\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01" ++
    "\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b" ++
    "\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04\x04\x00\x00\x01" ++
    "\x7d\x01\x02\x03\x00\x04\x11\x05\x12\x21\x31\x41\x06\x13\x51\x61\x07\x22\x71\x14" ++
    "\x32\x81\x91\xa1\x08\x23\x42\xb1\xc1\x15\x52\xd1\xf0\x24\x33\x62\x72\x82\x09\x0a" ++
    "\x16\x17\x18\x19\x1a\x25\x26\x27\x28\x29\x2a\x34\x35\x36\x37\x38\x39\x3a\x43\x44" ++
    "\x45\x46\x47\x48\x49\x4a\x53\x54\x55\x56\x57\x58\x59\x5a\x63\x64\x65\x66\x67\x68" ++
    "\x69\x6a\x73\x74\x75\x76\x77\x78\x79\x7a\x83\x84\x85\x86\x87\x88\x89\x8a\x92\x93" ++
    "\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5" ++
    "\xb6\xb7\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7" ++
    "\xd8\xd9\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1\xf2\xf3\xf4\xf5\xf6\xf7" ++
    "\xf8\xf9\xfa\xff\xc4\x00\x1f\x01\x00\x03\x01\x01\x01\x01\x01\x01\x01\x01\x01\x00" ++
    "\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xff\xc4\x00\xb5" ++
    "\x11\x00\x02\x01\x02\x04\x04\x03\x04\x07\x05\x04\x04\x00\x01\x02\x77\x00\x01\x02" ++
    "\x03\x11\x04\x05\x21\x31\x06\x12\x41\x51\x07\x61\x71\x13\x22\x32\x81\x08\x14\x42" ++
    "\x91\xa1\xb1\xc1\x09\x23\x33\x52\xf0\x15\x62\x72\xd1\x0a\x16\x24\x34\xe1\x25\xf1" ++
    "\x17\x18\x19\x1a\x26\x27\x28\x29\x2a\x35\x36\x37\x38\x39\x3a\x43\x44\x45\x46\x47" ++
    "\x48\x49\x4a\x53\x54\x55\x56\x57\x58\x59\x5a\x63\x64\x65\x66\x67\x68\x69\x6a\x73" ++
    "\x74\x75\x76\x77\x78\x79\x7a\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95" ++
    "\x96\x97\x98\x99\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7" ++
    "\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9" ++
    "\xda\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa\xff" ++
    "\xdb\x00\x43\x00\x01\x01\x01\x01\x01\x01\x02\x01\x01\x02\x03\x02\x02\x02\x03\x04" ++
    "\x03\x03\x03\x03\x04\x06\x04\x04\x04\x04\x04\x06\x07\x06\x06\x06\x06\x06\x06\x07" ++
    "\x07\x07\x07\x07\x07\x07\x07\x08\x08\x08\x08\x08\x08\x09\x09\x09\x09\x09\x0b\x0b" ++
    "\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\xff\xdb\x00\x43\x01\x02\x02\x02\x03\x03\x03\x05" ++
    "\x03\x03\x05\x0b\x08\x06\x08\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b" ++
    "\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b" ++
    "\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\x0b\xff\xdd\x00" ++
    "\x04\x00\x02\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00\xfe\x5a\xfc" ++
    "\x11\xfb\x24\xfd\xcf\xf4\x6f\xd3\xff\x00\xad\x5f\x5d\xf8\x2b\xf6\x4b\xce\xc0\x2d" ++
    "\xbf\x4a\xfd\xc0\xf0\x57\xec\x97\x9d\x80\x5b\x7e\x95\xf5\xef\x82\x3f\x64\x9f\xb9" ++
    "\xfe\x8d\xfa\x7f\xf5\xab\xe3\x72\xae\x33\xdb\xde\x3f\x17\xf0\xf7\xe9\x03\xf0\x7e" ++
    "\xf7\xf1\x3f\x0f\xfc\x11\xfb\x24\xfd\xcf\xf4\x6f\xd3\xff\x00\xad\x5f\x60\x78\x23" ++
    "\xf6\x49\xfb\x9f\xe8\xdf\xa7\xff\x00\x5a\xbf\x70\x3c\x11\xfb\x24\xfd\xcf\xf4\x6f" ++
    "\xd3\xff\x00\xad\x5f\x5e\xf8\x2f\xf6\x4b\xc6\xc0\x2d\xbf\x4a\xfd\x2b\x2a\xe3\x3d" ++
    "\xbd\xe3\xfb\x9b\xc3\xef\xa4\x17\xc1\xfb\xdf\xc4\xff\xd9";

/// Build a valid stored-deflate RGB8 (color_type=2) or RGBA8 (color_type=6) PNG in memory.
fn buildTestColorPng(a: std.mem.Allocator, w: u32, h: u32, with_alpha: bool) ![]u8 {
    const channels: usize = if (with_alpha) 4 else 3;
    const row_bytes: usize = 1 + @as(usize, w) * channels;
    const raw = try a.alloc(u8, @as(usize, h) * row_bytes);
    defer a.free(raw);
    const alpha_corners = [_]u8{ 0, 1, 127, 128, 254, 255 };
    for (0..h) |y| {
        const row = raw[y * row_bytes ..][0..row_bytes];
        row[0] = 0; // filter = None
        for (0..w) |x| {
            const dst = row[1 + x * channels ..];
            dst[0] = @truncate(x *% 11 +% y *% 5);
            dst[1] = @truncate(x *% 3 +% y *% 17 +% 41);
            dst[2] = @truncate(x *% 19 +% y *% 7 +% 97);
            if (with_alpha) {
                dst[3] = if (y < alpha_corners.len)
                    alpha_corners[y]
                else
                    @truncate((x +% y *% 13) & 0xff);
            }
        }
    }

    const n_blocks = (raw.len + 65534) / 65535;
    var z = try std.ArrayList(u8).initCapacity(a, 2 + raw.len + n_blocks * 5 + 4);
    defer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    var off: usize = 0;
    while (true) {
        const n = @min(raw.len - off, 65535);
        const last = off + n == raw.len;
        try z.append(a, @intFromBool(last));
        var len_hdr: [4]u8 = undefined;
        std.mem.writeInt(u16, len_hdr[0..2], @intCast(n), .little);
        std.mem.writeInt(u16, len_hdr[2..4], @intCast(~@as(u16, @intCast(n))), .little);
        try z.appendSlice(a, &len_hdr);
        try z.appendSlice(a, raw[off..][0..n]);
        off += n;
        if (last) break;
    }
    var adler: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler, std.hash.Adler32.hash(raw), .big);
    try z.appendSlice(a, &adler);

    var png = try std.ArrayList(u8).initCapacity(a, 64 + z.items.len);
    errdefer png.deinit(a);
    try png.appendSlice(a, &.{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a });
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    @memcpy(ihdr[8..13], &[_]u8{ 8, if (with_alpha) 6 else 2, 0, 0, 0 });
    for ([_]struct { []const u8, []const u8 }{ .{ "IHDR", &ihdr }, .{ "IDAT", z.items }, .{ "IEND", "" } }) |chunk| {
        var word: [4]u8 = undefined;
        std.mem.writeInt(u32, &word, @intCast(chunk[1].len), .big);
        try png.appendSlice(a, &word);
        const body_at = png.items.len;
        try png.appendSlice(a, chunk[0]);
        try png.appendSlice(a, chunk[1]);
        std.mem.writeInt(u32, &word, std.hash.Crc32.hash(png.items[body_at..]), .big);
        try png.appendSlice(a, &word);
    }
    return try png.toOwnedSlice(a);
}

test "packRgbaToRgb matches scalar extraction across edge lengths and ignores alpha byte" {
    const a = std.testing.allocator;
    for ([_]usize{ 0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 64, 127 }) |n| {
        const rgba = try a.alloc(u8, n * 4);
        defer a.free(rgba);
        const want = try a.alloc(u8, n * 3);
        defer a.free(want);
        const got = try a.alloc(u8, n * 3);
        defer a.free(got);
        for (0..n) |i| {
            rgba[i * 4 + 0] = @truncate(i *% 7 +% 1);
            rgba[i * 4 + 1] = @truncate(i *% 13 +% 3);
            rgba[i * 4 + 2] = @truncate(i *% 29 +% 5);
            rgba[i * 4 + 3] = @truncate(i *% 53); // arbitrary X/alpha byte must be ignored
            want[i * 3 + 0] = rgba[i * 4 + 0];
            want[i * 3 + 1] = rgba[i * 4 + 1];
            want[i * 3 + 2] = rgba[i * 4 + 2];
        }
        packRgbaToRgb(got, rgba, n);
        try std.testing.expectEqualSlices(u8, want, got);
    }
}

test "selective ImageIO codec gate routes JPEG and >2 MiB PNG while keeping small PNG/GIF/BMP on stb_image" {
    const a = std.testing.allocator;
    const is_macos = builtin.os.tag == .macos;

    // JPEG always routes to ImageIO on macOS.
    try std.testing.expectEqual(if (is_macos) ImageIoKind.jpeg else null, selectImageIoKind(test_jpeg_32x16));

    // Small PNG (<= 2 MiB, including exact threshold) stays on stb_image.
    const small_png = try buildTestColorPng(a, 16, 16, true);
    defer a.free(small_png);
    try std.testing.expect(small_png.len < LARGE_PNG_IMAGEIO_THRESHOLD);
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind(small_png));

    const png_sig = [_]u8{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    const boundary_png = try a.alloc(u8, LARGE_PNG_IMAGEIO_THRESHOLD);
    defer a.free(boundary_png);
    @memset(boundary_png, 0);
    @memcpy(boundary_png[0..8], &png_sig);
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind(boundary_png));

    const over_png = try a.alloc(u8, LARGE_PNG_IMAGEIO_THRESHOLD + 1);
    defer a.free(over_png);
    @memset(over_png, 0);
    @memcpy(over_png[0..8], &png_sig);
    try std.testing.expectEqual(if (is_macos) ImageIoKind.large_png else null, selectImageIoKind(over_png));

    // GIF, BMP, WebP, empty, and truncated magic stay off ImageIO.
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind("GIF89a\x01\x00\x01\x00"));
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind("BM\x00\x00\x00\x00"));
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind("RIFF\x00\x00\x00\x00WEBP"));
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind(""));
    try std.testing.expectEqual(@as(?ImageIoKind, null), selectImageIoKind("\xff\xd8"));
}

test "ImageIO decodes valid JPEG and preserves unrotated EXIF orientation matching stb_image" {
    const a = std.testing.allocator;
    for ([_][]const u8{ test_jpeg_32x16, test_jpeg_32x16_exif6 }) |jpg| {
        const stb_img = decodeRgbStb(a, jpg) orelse return error.StbDecodeFailed;
        defer stb_img.deinit(a);
        try std.testing.expectEqual(@as(u32, 32), stb_img.w);
        try std.testing.expectEqual(@as(u32, 16), stb_img.h);

        if (builtin.os.tag == .macos) {
            const iio = switch (decodeRgbImageIO(a, jpg, .jpeg, 32, 16)) {
                .ok => |d| d,
                else => return error.ImageIoDecodeFailed,
            };
            defer iio.deinit(a);
            try std.testing.expectEqual(@as(u32, 32), iio.w);
            try std.testing.expectEqual(@as(u32, 16), iio.h);
            try std.testing.expectEqual(stb_img.rgb.len, iio.rgb.len);

            var sum_abs: u64 = 0;
            for (stb_img.rgb, iio.rgb) |s, g| {
                sum_abs += if (s >= g) s - g else g - s;
            }
            const mae = @as(f64, @floatFromInt(sum_abs)) / @as(f64, @floatFromInt(stb_img.rgb.len));
            try std.testing.expect(mae < 5.0);
        }

        const owned = decodeRgbOwned(a, jpg) orelse return error.DecodeRgbOwnedFailed;
        defer owned.deinit(a);
        try std.testing.expectEqual(@as(u32, 32), owned.w);
        try std.testing.expectEqual(@as(u32, 16), owned.h);
    }

    // End-to-end base64 JPEG data URL through parseImageUrlContent.
    if (testVp("deepseek_v41")) |vp| {
        const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(test_jpeg_32x16.len));
        defer a.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, test_jpeg_32x16);
        const url = try std.fmt.allocPrint(a, "data:image/jpeg;base64,{s}", .{b64});
        defer a.free(url);
        const img = parseImageUrlContent(a, url, vp) orelse return error.JpegDataUrlDecodeFailed;
        defer a.free(img.pixels);
        try std.testing.expect(img.width > 0 and img.height > 0 and img.pixels.len > 0);
    }
}

test "ImageIO enforces edge and megapixel DoS caps before decoding pixels or allocating buffers" {
    if (builtin.os.tag != .macos) return;
    const a = std.testing.allocator;

    // Locate SOF0 (FF C0 00 11 08 <H:u16be> <W:u16be>) in the valid JPEG fixture.
    const sof_sig = "\xff\xc0\x00\x11\x08";
    const sof_at = std.mem.indexOf(u8, test_jpeg_32x16, sof_sig) orelse return error.MissingSof0;

    const cases = [_]struct { w: u16, h: u16 }{
        .{ .w = MAX_IMAGE_EDGE + 1, .h = 16 }, // exceeds MAX_IMAGE_EDGE (16384)
        .{ .w = 16, .h = MAX_IMAGE_EDGE + 1 }, // exceeds MAX_IMAGE_EDGE vertically
        .{ .w = 9000, .h = 9000 }, // both edges <= 16384, but 81 MP > 64 MP
    };
    for (cases) |c| {
        const crafted = try a.dupe(u8, test_jpeg_32x16);
        defer a.free(crafted);
        std.mem.writeInt(u16, crafted[sof_at + 5 ..][0..2], c.h, .big);
        std.mem.writeInt(u16, crafted[sof_at + 7 ..][0..2], c.w, .big);

        // Failing allocator guarantees zero Zig buffer allocations happen before rejection.
        const res = decodeRgbImageIO(std.testing.failing_allocator, crafted, .jpeg, null, null);
        try std.testing.expectEqual(ImageIoDecodeResult.too_large, res);
        try std.testing.expectEqual(ImageHeaderResult.too_large, probeImageHeader(crafted));
        try std.testing.expect(decodeRgbOwned(std.testing.failing_allocator, crafted) == null);
    }
}

test "large >2 MiB transparent RGBA and opaque RGB PNGs decode bit-exact (0 diff) via ImageIO vs stb_image" {
    const a = std.testing.allocator;

    // 768x768 RGBA8 stored-deflate PNG (~2.25 MiB > 2 MiB threshold) with all alpha corners.
    const big_rgba_png = try buildTestColorPng(a, 768, 768, true);
    defer a.free(big_rgba_png);
    try std.testing.expect(big_rgba_png.len > LARGE_PNG_IMAGEIO_THRESHOLD);

    const stb_rgba = decodeRgbStb(a, big_rgba_png) orelse return error.StbRgbaFailed;
    defer stb_rgba.deinit(a);
    const owned_rgba = decodeRgbOwned(a, big_rgba_png) orelse return error.OwnedRgbaFailed;
    defer owned_rgba.deinit(a);
    try std.testing.expectEqual(stb_rgba.w, owned_rgba.w);
    try std.testing.expectEqual(stb_rgba.h, owned_rgba.h);
    try std.testing.expectEqualSlices(u8, stb_rgba.rgb, owned_rgba.rgb);

    if (builtin.os.tag == .macos) {
        try std.testing.expectEqual(@as(?ImageIoKind, .large_png), selectImageIoKind(big_rgba_png));
        const iio_rgba = switch (decodeRgbImageIO(a, big_rgba_png, .large_png, 768, 768)) {
            .ok => |d| d,
            else => return error.ImageIoLargeRgbaFailed,
        };
        defer iio_rgba.deinit(a);
        try std.testing.expectEqualSlices(u8, stb_rgba.rgb, iio_rgba.rgb);
    }

    // 860x860 opaque RGB8 stored-deflate PNG (~2.12 MiB > 2 MiB threshold).
    const big_rgb_png = try buildTestColorPng(a, 860, 860, false);
    defer a.free(big_rgb_png);
    try std.testing.expect(big_rgb_png.len > LARGE_PNG_IMAGEIO_THRESHOLD);

    const stb_rgb = decodeRgbStb(a, big_rgb_png) orelse return error.StbRgbFailed;
    defer stb_rgb.deinit(a);
    const owned_rgb = decodeRgbOwned(a, big_rgb_png) orelse return error.OwnedRgbFailed;
    defer owned_rgb.deinit(a);
    try std.testing.expectEqualSlices(u8, stb_rgb.rgb, owned_rgb.rgb);

    if (builtin.os.tag == .macos) {
        const iio_rgb = switch (decodeRgbImageIO(a, big_rgb_png, .large_png, 860, 860)) {
            .ok => |d| d,
            else => return error.ImageIoLargeRgbFailed,
        };
        defer iio_rgb.deinit(a);
        try std.testing.expectEqualSlices(u8, stb_rgb.rgb, iio_rgb.rgb);
    }
}

test "malformed and truncated JPEGs safely fall back or return null with zero leaks" {
    const a = std.testing.allocator;
    const unparseable_cases = [_][]const u8{
        "\xff\xd8\xff",
        "\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01",
        "\xff\xd8\xff\xc0\x00\x05\x08\x00\x10",
        test_jpeg_32x16[0..64],
    };
    for (unparseable_cases) |bad| {
        try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, bad, .jpeg, null, null));
        try std.testing.expect(decodeRgbOwned(a, bad) == null);
    }

    // Truncated after SOF0 / mid-tables: ImageIO cleanly falls back (no crash, no leak);
    // stb_image fallback either rejects or produces a valid bounded buffer (which we free).
    for ([_][]const u8{
        test_jpeg_32x16[0 .. test_jpeg_32x16.len / 2],
        test_jpeg_32x16[0 .. (test_jpeg_32x16.len * 3) / 4],
    }) |trunc| {
        try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, trunc, .jpeg, null, null));
        if (decodeRgbOwned(a, trunc)) |d| {
            defer d.deinit(a);
            try std.testing.expectEqual(@as(u32, 32), d.w);
            try std.testing.expectEqual(@as(u32, 16), d.h);
        }
    }

    // Mismatched expected dimensions trigger clean fallback without leaking.
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, test_jpeg_32x16, .jpeg, 16, 32));
}

fn findJpegSosOffset(jpg: []const u8) !usize {
    if (jpg.len < 4 or jpg[0] != 0xFF or jpg[1] != 0xD8) return error.InvalidJpeg;
    var pos: usize = 2;
    while (pos < jpg.len) {
        if (jpg[pos] != 0xFF) return error.InvalidJpeg;
        while (pos < jpg.len and jpg[pos] == 0xFF) : (pos += 1) {}
        if (pos >= jpg.len) return error.InvalidJpeg;
        const marker = jpg[pos];
        pos += 1;
        if (marker == 0xD8 or marker == 0x01 or (marker >= 0xD0 and marker <= 0xD7)) continue;
        if (pos + 2 > jpg.len) return error.InvalidJpeg;
        const seg_len: usize = std.mem.readInt(u16, jpg[pos..][0..2], .big);
        if (marker == 0xDA) return pos - 2;
        pos += seg_len;
    }
    return error.MissingSos;
}

fn buildJpegWithExifThumbnail(a: std.mem.Allocator, base_jpg: []const u8) ![]u8 {
    // Embed an APP1 segment after SOI containing a dummy thumbnail with an inner FF D9 EOI marker.
    const app1_body = "Exif\x00\x00\xFF\xD8\x01\x02\x03\xFF\xD9";
    const seg_len: u16 = @intCast(2 + app1_body.len);
    var out = try std.ArrayList(u8).initCapacity(a, base_jpg.len + 4 + app1_body.len);
    errdefer out.deinit(a);
    try out.appendSlice(a, base_jpg[0..2]); // SOI FF D8
    try out.appendSlice(a, &.{ 0xFF, 0xE1 }); // APP1
    var len_bytes: [2]u8 = undefined;
    std.mem.writeInt(u16, &len_bytes, seg_len, .big);
    try out.appendSlice(a, &len_bytes);
    try out.appendSlice(a, app1_body);
    try out.appendSlice(a, base_jpg[2..]);
    return try out.toOwnedSlice(a);
}

fn buildTruncatedIdatPngWithValidIend(a: std.mem.Allocator, valid_png: []const u8, keep_idat_frac_num: usize, keep_idat_frac_den: usize) ![]u8 {
    // Parse IHDR and IDAT from `valid_png` (single-IDAT test PNG), truncate IDAT payload,
    // recompute a valid IDAT CRC-32, and append a valid 12-byte IEND chunk.
    if (valid_png.len < 8 + 25 + 12) return error.InvalidPng;
    const ihdr_chunk = valid_png[8 .. 8 + 25];
    const idat_pos: usize = 8 + 25;
    const orig_idat_len: usize = std.mem.readInt(u32, valid_png[idat_pos..][0..4], .big);
    if (!std.mem.eql(u8, valid_png[idat_pos + 4 ..][0..4], "IDAT")) return error.MissingIdat;
    const orig_idat = valid_png[idat_pos + 8 ..][0..orig_idat_len];
    const trunc_len = @max(@as(usize, 8), (orig_idat_len * keep_idat_frac_num) / keep_idat_frac_den);

    var out = try std.ArrayList(u8).initCapacity(a, 8 + 25 + 12 + trunc_len + 12);
    errdefer out.deinit(a);
    try out.appendSlice(a, valid_png[0..8]);
    try out.appendSlice(a, ihdr_chunk);

    var word: [4]u8 = undefined;
    std.mem.writeInt(u32, &word, @intCast(trunc_len), .big);
    try out.appendSlice(a, &word);
    const body_at = out.items.len;
    try out.appendSlice(a, "IDAT");
    try out.appendSlice(a, orig_idat[0..trunc_len]);
    std.mem.writeInt(u32, &word, std.hash.Crc32.hash(out.items[body_at..]), .big);
    try out.appendSlice(a, &word);

    // Valid 12-byte IEND chunk (len = 0, CRC = 0xAE426082).
    try out.appendSlice(a, &.{ 0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82 });
    return try out.toOwnedSlice(a);
}

test "H2-2: JPEG framing rejects early-scan truncations (sos+10/20/50) and preserves EXIF-thumbnail fast path" {
    const a = std.testing.allocator;
    const sos = try findJpegSosOffset(test_jpeg_32x16);

    // (a) Early-scan truncations right after SOS must NOT return .ok from ImageIO.
    for ([_]usize{ 10, 20, 50 }) |delta| {
        const cut = @min(sos + delta, test_jpeg_32x16.len - 2);
        const trunc = test_jpeg_32x16[0..cut];
        try std.testing.expect(!jpegHasCompleteFraming(trunc));
        try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, trunc, .jpeg, null, null));
    }

    // (b) Valid JPEG with embedded EXIF thumbnail FF D9 (and optional trailing zero padding) still takes fast path.
    const exif_thumb_jpg = try buildJpegWithExifThumbnail(a, test_jpeg_32x16);
    defer a.free(exif_thumb_jpg);
    try std.testing.expect(jpegHasCompleteFraming(exif_thumb_jpg));

    const exif_sos = try findJpegSosOffset(exif_thumb_jpg);
    for ([_]usize{ 10, 20, 50 }) |delta| {
        const cut = @min(exif_sos + delta, exif_thumb_jpg.len - 2);
        try std.testing.expect(!jpegHasCompleteFraming(exif_thumb_jpg[0..cut]));
        try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, exif_thumb_jpg[0..cut], .jpeg, null, null));
    }
    // Truncated right after the embedded EXIF thumbnail's FF D9 (before main SOS) must also reject.
    const thumb_eoi_end = std.mem.indexOf(u8, exif_thumb_jpg, "\xFF\xD9").? + 2;
    try std.testing.expect(!jpegHasCompleteFraming(exif_thumb_jpg[0..thumb_eoi_end]));
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, exif_thumb_jpg[0..thumb_eoi_end], .jpeg, null, null));

    const padded_jpg = try std.mem.concat(a, u8, &.{ exif_thumb_jpg, "\x00\x00\x00\x00" });
    defer a.free(padded_jpg);
    try std.testing.expect(jpegHasCompleteFraming(padded_jpg));

    if (builtin.os.tag == .macos) {
        const stb_ref = decodeRgbStb(a, exif_thumb_jpg) orelse return error.StbExifFailed;
        defer stb_ref.deinit(a);
        for ([_][]const u8{ exif_thumb_jpg, padded_jpg }) |jpg| {
            const iio = switch (decodeRgbImageIO(a, jpg, .jpeg, 32, 16)) {
                .ok => |d| d,
                else => return error.ImageIoExifThumbFailed,
            };
            defer iio.deinit(a);
            try std.testing.expectEqual(stb_ref.w, iio.w);
            try std.testing.expectEqual(stb_ref.h, iio.h);
        }
    }
}

test "H2-2: PNG framing and bottom-row guard reject truncated IDAT (with or without IEND) and bad IDAT CRC" {
    const a = std.testing.allocator;

    // 64x64 RGBA PNG for direct ImageIO + stb_image checks.
    const valid_64 = try buildTestColorPng(a, 64, 64, true);
    defer a.free(valid_64);
    try std.testing.expect(pngHasCompleteFraming(valid_64));

    // (c) Truncated IDAT without IEND (both small direct and >2 MiB threshold via decodeRgbOwned).
    const trunc_no_iend = valid_64[0 .. valid_64.len / 2];
    try std.testing.expect(!pngHasCompleteFraming(trunc_no_iend));
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, trunc_no_iend, .large_png, 64, 64));
    try std.testing.expect(decodeRgbOwned(a, trunc_no_iend) == null);

    // (d) Truncated IDAT WITH valid recomputed IDAT CRC and valid trailing IEND chunk.
    const trunc_with_iend = try buildTruncatedIdatPngWithValidIend(a, valid_64, 1, 2);
    defer a.free(trunc_with_iend);
    try std.testing.expect(pngHasCompleteFraming(trunc_with_iend));
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, trunc_with_iend, .large_png, 64, 64));
    try std.testing.expect(decodeRgbOwned(a, trunc_with_iend) == null);

    // (e) Bad IDAT CRC-32 must trigger ImageIO fallback immediately.
    const bad_crc_png = try a.dupe(u8, valid_64);
    defer a.free(bad_crc_png);
    bad_crc_png[bad_crc_png.len - 12 - 1] ^= 0xFF; // flip last byte of IDAT CRC (right before 12-byte IEND)
    try std.testing.expect(!pngHasCompleteFraming(bad_crc_png));
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, bad_crc_png, .large_png, 64, 64));

    // Also verify end-to-end >2 MiB PNG path (`selectImageIoKind == .large_png`) rejects both truncation classes.
    const big_png = try buildTestColorPng(a, 768, 768, true);
    defer a.free(big_png);
    try std.testing.expect(big_png.len > LARGE_PNG_IMAGEIO_THRESHOLD);
    const big_trunc_no_iend = big_png[0 .. LARGE_PNG_IMAGEIO_THRESHOLD + 64 * 1024];
    try std.testing.expect(big_trunc_no_iend.len > LARGE_PNG_IMAGEIO_THRESHOLD);
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, big_trunc_no_iend, .large_png, 768, 768));
    try std.testing.expect(decodeRgbOwned(a, big_trunc_no_iend) == null);

    const big_trunc_with_iend = try buildTruncatedIdatPngWithValidIend(a, big_png, 9, 10);
    defer a.free(big_trunc_with_iend);
    try std.testing.expect(big_trunc_with_iend.len > LARGE_PNG_IMAGEIO_THRESHOLD);
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, big_trunc_with_iend, .large_png, 768, 768));
    try std.testing.expect(decodeRgbOwned(a, big_trunc_with_iend) == null);

    // Near-end truncation (missing only the last few bytes of the bottom scanline + Adler-32) with valid CRC + IEND.
    const near_end_trunc = try buildTruncatedIdatPngWithValidIend(a, valid_64, 999, 1000);
    defer a.free(near_end_trunc);
    try std.testing.expect(pngHasCompleteFraming(near_end_trunc));
    try std.testing.expectEqual(ImageIoDecodeResult.fallback, decodeRgbImageIO(a, near_end_trunc, .large_png, 64, 64));
    try std.testing.expect(decodeRgbOwned(a, near_end_trunc) == null);
}

test "T2-3: a `;base64,` marker is only looked for inside the data URL header" {
    const a = std.testing.allocator;

    // A header that fits RFC 2397's MIME + parameters: the marker is found.
    const short = "data:image/png;base64,AAAA";
    try std.testing.expectEqual(@as(?usize, 14), base64Marker(short));

    // A marker past the header bound is not a data URL this codebase decodes,
    // and the scan never walks the payload to say so.
    var late = std.ArrayList(u8).empty;
    defer late.deinit(a);
    try late.appendSlice(a, "data:image/png");
    try late.appendNTimes(a, 'A', MAX_DATA_URL_HEADER);
    try late.appendSlice(a, ";base64,AAAA");
    try std.testing.expect(base64Marker(late.items) == null);

    // The old linear scan paid the whole payload; the bounded one stops at 256 B.
    const malformed = "data:image/png;AAAA";
    var big = std.ArrayList(u8).empty;
    defer big.deinit(a);
    try big.appendSlice(a, malformed);
    try big.appendNTimes(a, 'A', 4096);
    try std.testing.expect(base64Marker(big.items) == null);
    try std.testing.expectEqualStrings("the data URL is not base64 (data:image/jpeg|png|gif|bmp|webp;base64,...)", imageRejectReason(big.items));
    switch (parseVideoDataUrl(big.items)) {
        .err => |e| try std.testing.expectEqualStrings("the data URL is not base64 (data:video/mp4|quicktime|x-matroska;base64,...)", e),
        .ok => return error.ExpectedRejection,
    }
    // A bounded marker still parses: only the offset moved, not the semantics.
    try std.testing.expect(base64Marker("data:video/mp4;base64,AAAA") == @as(?usize, 14));
}

/// Reads one f32 out of a pixel buffer without asserting the buffer's alignment.
fn pixelF32At(bytes: []const u8, idx: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little));
}

/// Asserts every value of a patch buffer built from a uniform red source: channel 0 is
/// (255/255 - 0.5)/0.5 == 1.0, channels 1 and 2 are (0/255 - 0.5)/0.5 == -1.0.
fn expectUniformRedPatches(bytes: []const u8, feat: usize, vp: chat_mod.VisionPreproc) !void {
    const per_channel = @as(usize, vp.tps) * vp.patch * vp.patch;
    try std.testing.expectEqual(@as(usize, 0), (bytes.len / 4) % feat);
    for (0..bytes.len / 4) |i| {
        const want: f32 = if ((i % feat) / per_channel == 0) 1.0 else -1.0;
        try std.testing.expectApproxEqAbs(want, pixelF32At(bytes, i), 1e-4);
    }
}

test "T2-3: an image's patches are built once, straight into the buffer its reader frees" {
    const a = std.testing.allocator;
    const vp: chat_mod.VisionPreproc = .{ .mode = arch_media.modeNamed("qwen") orelse .none, .patch = 16, .merge = 2, .tps = 2 };
    if (!arch_media.servesMode(vp.mode)) return error.SkipZigTest;

    const url = "data:image/png;base64," ++ test_png_red;
    const img = parseImageUrlContent(a, url, vp) orelse return error.DecodeFailed;
    defer a.free(img.pixels);

    const feat: usize = 3 * @as(usize, vp.patch) * vp.patch * vp.tps;
    try std.testing.expectEqual(@as(usize, img.grid_h) * img.grid_w * feat * 4, img.pixels.len);
    // The bytes are f32 patches: a 4-aligned buffer is written in place, and the
    // reader never reinterprets it, so the allocator's own u8 alignment stands.
    try std.testing.expect(std.mem.isAligned(@intFromPtr(img.pixels.ptr), @alignOf(f32)));
    try std.testing.expectEqual(@as(usize, 0), img.pixels.len % 4);
    // A uniform red 8x8 source: red patch values are 1.0, green/blue are -1.0.
    try expectUniformRedPatches(img.pixels, feat, vp);
}

test "T2-3: every video frame is base64-decoded once and normalizes like the image it repeats" {
    const a = std.testing.allocator;
    const vp: chat_mod.VisionPreproc = .{ .mode = arch_media.modeNamed("qwen") orelse .none, .patch = 16, .merge = 2, .tps = 2 };
    if (!arch_media.servesMode(vp.mode) or !arch_media.hasVideo(vp)) return error.SkipZigTest;

    const url = "data:image/png;base64," ++ test_png_red;
    const frames = [_][]const u8{ url, url };
    var list = std.ArrayList(chat_mod.VideoData).empty;
    defer list.deinit(a);
    try std.testing.expect(appendVideoUrlContent(a, &list, &frames, vp));
    try std.testing.expectEqual(@as(usize, 1), list.items.len);
    const vid = list.items[0];
    defer a.free(vid.pixels);
    try std.testing.expectEqual(@as(u32, 1), vid.grid_t);

    // Pass 2 reads the bytes pass 1 already decoded, so the whole group is the
    // one image decode of a uniform red frame: red values are 1.0, green/blue -1.0.
    const feat: usize = 3 * @as(usize, vp.patch) * vp.patch * vp.tps;
    const want_len = @as(usize, vid.grid_t) * @as(usize, vid.grid_h) * vid.grid_w * feat * 4;
    try std.testing.expectEqual(want_len, vid.pixels.len);
    try expectUniformRedPatches(vid.pixels, feat, vp);

    // A frame that is not a readable image is refused, never half-decoded.
    const bad = [_][]const u8{ url, "data:image/png;base64,AAAA" };
    switch (decodeVideoUrlContentChecked(a, &bad, vp, MAX_VIDEO_OUTPUT_PIXELS)) {
        .unreadable => {},
        else => return error.ExpectedRejection,
    }
}
