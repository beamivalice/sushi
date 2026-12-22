//! Pure host-tier chat/media message data layouts shared across `src/chat.zig`,
//! `src/arch/chat_vtable.zig`, `src/arch/chat.zig`, `src/arch/vtable.zig`, and `src/arch/media.zig`.
//!
//! Imports ONLY `std`, `arch/meta.zig`, and `template/origin.zig` so chat/media vtables
//! never import `src/chat.zig`, `src/template/template.zig`, or `src/text/tokenizer.zig`.
const std = @import("std");
const meta = @import("arch/meta.zig");
const origin = @import("template/origin.zig");

pub const ToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8, // JSON string
};

/// Client-requested image detail level (`image_url.detail` / `input_image.detail`).
pub const ImageDetail = enum { auto, low, high };

/// Raw image pixel data for vision encoder (float32, CHW format).
pub const ImageData = struct {
    pixels: []const u8, // merge-order patches [N*1536*4] for a patch-grid tower.
    width: u32,
    height: u32,
    // Full patch grid (h=resized_H/patch, w=resized_W/patch): `pixels` holds the
    // processor's merge-order pixel_values. Every served processor plans one.
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    /// `pixels` is still the encoded file (JPEG/PNG/WebP) and `width`/`height`/`grid_*` are the plan the
    /// processor will reach; the tower's turn decodes it, so a request holds the compressed bytes only.
    undecoded: bool = false,
    /// Client-requested detail level (`"low"` skips Step-5 local sub-crops; `"high"` / `"auto"` use full tiling).
    detail: ImageDetail = .auto,
};

/// Per-request image preprocessing selector, derived from the loaded model's
/// config. Threaded into `parseImageUrlContent`/`decodeImageToPixels` so decode
/// stays race-safe (no global state) under `--max-concurrent >= 2`.
pub const VisionPreproc = struct {
    /// Which processor produced `ImageData.pixels`: `none` when no enabled arch claims the config, else one of the
    /// patch-grid towers (each with its own resize + patch order).
    mode: meta.Mode = .none,
    patch: u32 = 16,
    tps: u32 = 2,
    merge: u32 = 2,
    min_pixels: u32 = 0,
    max_pixels: u32 = 0,
    /// Resize cap and floor are on MERGED tokens rather than raw pixels when non-zero.
    max_tokens: u32 = 0,
    max_video_tokens: u32 = 0,
    min_tokens: u32 = 0,
    /// dsv41: an image wider than this many heights is stretched into the capped canvas (0 = no cap).
    max_wh_ratio: u32 = 0,
};

/// Raw mono 16 kHz audio samples for a unified audio embedder.
/// Bytes are little-endian float32 PCM; an encoder frames them into 640-sample
/// tokens (40 ms @ 16 kHz) and projects each straight into language-model space.
pub const AudioData = struct {
    samples: []const u8, // Raw float32-LE bytes (n_samples * 4)
};

/// Qwen3-VL video: pre-patchified pixel_values for ALL `grid_t` temporal-patch
/// groups, concatenated (see `vision_common.buildPixelValuesVideo` /
/// `QwenVision.forwardVideo`) — the video-equivalent of `ImageData.pixels`'s
/// Qwen merge-order layout. `grid_t` is a TEMPORAL PATCH count (raw sampled
/// frames grouped `tps`-at-a-time), not a raw frame count; `grid_h`/`grid_w`
/// are the shared per-frame patch grid every frame in the video was resized to.
pub const VideoData = struct {
    pixels: []const u8, // merge-order patches [grid_t*(grid_h*grid_w)*feat*4]
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
    /// Rate of the pre-sampled input frames. GLM uses it for frame timestamps.
    fps: f64 = 24,
};

/// Where one image or video sits in `Message.content`: the template renders
/// its placeholder at byte offset `at`. Parts of a kind consume the message's
/// `images` / `videos` in order.
pub const MediaPart = struct {
    at: usize,
    kind: Kind,

    pub const Kind = enum { image, video };
};

pub const PlacedMedia = struct {
    kind: MediaPart.Kind,
    start: usize,
    rows: usize,
    token_len: usize = 0,
};

pub const Message = struct {
    role: []const u8,
    content: []const u8,
    tool_calls: ?[]const ToolCall = null,
    tool_call_id: ?[]const u8 = null,
    images: ?[]const ImageData = null, // Preprocessed image data for vision
    videos: ?[]const VideoData = null, // Preprocessed video data for vision
    audio: ?[]const AudioData = null, // Raw PCM for the unified audio embedder
    media_parts: ?[]const MediaPart = null,
    /// Reasoning the client round-trips on assistant HISTORY messages
    /// (`reasoning_content`/`reasoning` on chat completions, `thinking`
    /// blocks on /v1/messages). Templates that persist reasoning across
    /// turns read it; templates that strip history reasoning
    /// never reference the field and render unchanged.
    reasoning_content: ?[]const u8 = null,
    /// DeepSeek-V4.1's quick instruction (`action`, `query`, `authority`, ...): the template opens this message's
    /// transition with the instruction's own token instead of a plain assistant turn.
    task: ?[]const u8 = null,
    /// Who wrote each byte of `content` when the server put it together from its own text and the client's (the tool
    /// fallbacks); null when all of it is the role's.
    content_origins: ?[]const origin.Run = null,

    /// A message a client sent with nothing in it: no text, call, media or reasoning. Every surface's reader drops
    /// one, so a conversation renders the same prompt on each; a tool result is kept, empty or not, and so is a
    /// reminder turn, whose header is all it carries.
    pub fn carriesNothing(self: Message) bool {
        return self.content.len == 0 and self.tool_calls == null and self.images == null and self.videos == null and
            self.audio == null and self.reasoning_content == null and self.task == null and
            !std.mem.eql(u8, self.role, "tool") and !std.mem.eql(u8, self.role, "latest_reminder");
    }
};
