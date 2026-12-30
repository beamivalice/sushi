const std = @import("std");
const mlx = @import("tensor.zig");
const model_mod = @import("model.zig");
const vision_mod = @import("vision.zig");
const vision_emb_cache = @import("vision_emb_cache.zig");
const encode_media = @import("tensor/plan/encode_media.zig");
const chat_mod = @import("text_chat.zig").chat;
const log = @import("log.zig");
const io_util = @import("io_util.zig");
const arch_serve = @import("arch/handle.zig");
const arch_media = @import("arch/media.zig");
const mt = @import("media_types.zig");
const media_state = @import("media_state.zig");

const ModelConfig = model_mod.ModelConfig;
const VisionEncoder = vision_mod.VisionEncoder;
const testing = std.testing;

pub const vision_headroom_error = mt.vision_headroom_error;
pub const image_undecodable_error = mt.image_undecodable_error;
pub const encode_cancelled_error = mt.encode_cancelled_error;
pub const MediaBlock = mt.MediaBlock;
pub const DeferredMedia = mt.DeferredMedia;
pub const MediaRefusal = mt.MediaRefusal;
pub const MediaSkip = mt.MediaSkip;
pub const skippedMedia = mt.skippedMedia;
pub const EncodedMedia = mt.EncodedMedia;
pub const EncodeSteps = mt.EncodeSteps;
pub const EncodeStep = mt.EncodeStep;
pub const EncodeContext = mt.EncodeContext;
pub const EncodeTarget = mt.EncodeTarget;
pub const orphan_vision_cap = mt.orphan_vision_cap;
pub const freeVisionArray = mt.freeVisionArray;
pub const decode_workers = mt.decode_workers;
pub const decode_window_max_bytes = mt.decode_window_max_bytes;

/// The encode of what a restored prefix leaves uncovered, as a cursor the scheduler's loop steps between other
/// requests' ticks: `begin` returns by value (move-safe: `EncodeRun` holds no pointer into `self.req`),
/// `step` until `.done`, then `finish`; `end` after either.
pub const MediaEncode = struct {
    ctx: EncodeContext,
    d: *DeferredMedia,
    skip: MediaSkip,
    images: []const chat_mod.ImageData,
    videos: []const chat_mod.VideoData,
    rows: usize,
    pix: []VisionImagePixels = &.{},
    vids: []VisionVideoPixels = &.{},
    order: []chat_mod.MediaPart.Kind = &.{},
    req: VisionEncodeRequest,
    run: ?EncodeRun = null,
    /// The steps' own time: what ran between them is other requests'.
    encode_ns: u64 = 0,
    logged: bool = false,

    /// Encodes what `consumed_rows` of restored prefix leaves uncovered and returns an initialized,
    /// trivially relocatable `MediaEncode` by value (zero internal self-pointers).
    pub fn begin(sch: anytype, model: anytype, d: *DeferredMedia, consumed_rows: usize, steps: EncodeSteps) !MediaEncode {
        const ctx = EncodeContext.from(sch);
        const target = EncodeTarget.from(model);
        const skip = skippedMedia(d.blocks, consumed_rows);
        const blocks = d.blocks[skip.blocks..];
        var rows: usize = 0;
        for (blocks) |b| rows += b.rows;
        var out: MediaEncode = .{
            .ctx = ctx,
            .d = d,
            .skip = skip,
            .images = d.images[skip.images..],
            .videos = d.videos[skip.videos..],
            .rows = rows,
            .req = .{ .model = target, .images = &.{}, .allocator = ctx.allocator, .steps = steps },
        };
        // The restore covers every block: nothing to encode.
        if (blocks.len == 0) return out;
        errdefer out.end();
        const allocator = ctx.allocator;
        out.pix = try allocator.alloc(VisionImagePixels, out.images.len);
        for (out.images, out.pix) |img, *p| p.* = .{ .pixels = img.pixels, .width = @intCast(img.width), .height = @intCast(img.height), .grid_h = img.grid_h, .grid_w = img.grid_w, .undecoded = img.undecoded };
        out.vids = try allocator.alloc(VisionVideoPixels, out.videos.len);
        for (out.videos, out.vids) |vid, *v| v.* = .{ .pixels = vid.pixels, .grid_t = vid.grid_t, .grid_h = vid.grid_h, .grid_w = vid.grid_w };
        out.order = try allocator.alloc(chat_mod.MediaPart.Kind, blocks.len);
        for (blocks, out.order) |b, *k| k.* = b.kind;
        const cfg = target.config.?;
        out.req.images = out.pix;
        out.req.videos = out.vids;
        out.req.order = out.order;
        if (d.decoded.len == d.images.len) out.req.predecoded = d.decoded[skip.images..];
        out.req.bill_bytes = if (cfg.qv_heads == 0) 0 else if (ctx.vision.encode_bill) |bill| media_state.VisionHooks.callEncodeBill(bill, cfg, out.images, out.videos, rows) else 0;
        out.run = EncodeRun.begin(ctx, &out.req);
        return out;
    }

    /// Steps the encode has left: its images and its videos' frame groups.
    pub fn stepsLeft(self: *const MediaEncode) u32 {
        const run = self.run orelse return 0;
        if (run.state == .over) return 0;
        var n: usize = self.images.len - run.next_image;
        for (self.videos[run.next_video..]) |vid| n += vid.grid_t;
        return @intCast(@max(1, n -| run.group));
    }

    pub fn step(self: *MediaEncode) EncodeStep {
        const run = if (self.run) |*r| r else return .done;
        const sw = io_util.Stopwatch.init(self.ctx.io);
        defer self.encode_ns +|= sw.read();
        return run.step(&self.req);
    }

    /// What the encode made, once `step` said `.done`. `embeddings` is null when the restore covers every block; its
    /// row 0 is placeholder row `skipped_rows` of the prompt.
    pub fn finish(self: *MediaEncode, refusal: *?MediaRefusal) !EncodedMedia {
        const d = self.d;
        const req = &self.req;
        const decode_ns = d.decode_ns + req.decode_ns;
        var encoded = false;
        self.logged = true;
        defer if (encoded) {
            if (req.cached_images > 0) {
                log.info("  Multimodal: encoded {d} of {d} image(s) ({d} cached) and {d} of {d} video(s), {d} of {d} soft tokens (the restored prefix holds {d}): decode {d} ms, encode {d} ms\n", .{
                    self.images.len -| req.cached_images, d.images.len,
                    req.cached_images,                    self.videos.len,
                    d.videos.len,                         self.rows,
                    self.rows + self.skip.rows,           self.skip.rows,
                    decode_ns / std.time.ns_per_ms,       self.encode_ns / std.time.ns_per_ms,
                });
            } else {
                log.info("  Multimodal: encoded {d} of {d} image(s) and {d} of {d} video(s), {d} of {d} soft tokens (the restored prefix holds {d}): decode {d} ms, encode {d} ms\n", .{
                    self.images.len,                     d.images.len,
                    self.videos.len,                     d.videos.len,
                    self.rows,                           self.rows + self.skip.rows,
                    self.skip.rows,                      decode_ns / std.time.ns_per_ms,
                    self.encode_ns / std.time.ns_per_ms,
                });
            }
        } else self.logFailed();
        if (self.run == null) {
            encoded = true;
            return .{ .embeddings = null, .skipped_rows = self.skip.rows };
        }
        const cfg = req.model.config.?;
        if (req.errorName()) |name| {
            if (std.mem.eql(u8, name, encode_cancelled_error)) return error.Cancelled;
            if (std.mem.eql(u8, name, image_undecodable_error)) {
                refusal.* = MediaRefusal.init(false, "image {d} could not be decoded: the payload is not a readable JPEG, PNG, GIF, BMP or WebP image", .{self.skip.images + req.failed_image + 1});
                return error.MediaRefused;
            }
            // A refusal for memory is the request's own 503, as a prefill's is.
            if (std.mem.eql(u8, name, "TransientCapExceeded")) return error.TransientCapExceeded;
            if (std.mem.eql(u8, name, "OutOfMemory")) return error.OutOfMemory;
            const fit = if (std.mem.eql(u8, name, vision_headroom_error)) (if (self.ctx.vision.fit_fault) |f| media_state.VisionHooks.callFitFault(f, cfg, self.images, self.videos, self.rows, req.available_bytes) else null) else null;
            refusal.* = fit orelse MediaRefusal.init(true, "vision encoding failed: {s}", .{name});
            return error.MediaRefused;
        }
        const arr = req.result orelse return error.MediaRefused;
        req.result = null;
        if (req.n_vision_tokens + req.n_video_tokens != self.rows) {
            refusal.* = MediaRefusal.init(true, "vision encoder produced {d} rows for {d} placeholder tokens", .{ req.n_vision_tokens + req.n_video_tokens, self.rows });
            freeVisionArray(arr);
            return error.MediaRefused;
        }
        encoded = true;
        return .{ .embeddings = arr, .skipped_rows = self.skip.rows };
    }

    fn logFailed(self: *const MediaEncode) void {
        log.info("  Multimodal: the encode of {d} image(s) and {d} video(s), {d} soft tokens, failed after {d} ms\n", .{
            self.images.len, self.videos.len, self.rows, self.encode_ns / std.time.ns_per_ms,
        });
    }

    /// Frees what the encode still holds; one that never reached `finish` (its request ended first) says so.
    pub fn end(self: *MediaEncode) void {
        const allocator = self.ctx.allocator;
        const turn = arch_serve.turnFor(self.req.model.handle, self.req.model.config);
        defer turn.end();
        if (self.run) |*r| {
            if (!self.logged) self.logFailed();
            r.end(&self.req);
        }
        self.run = null;
        if (self.req.result) |arr| freeVisionArray(arr);
        self.req.result = null;
        if (self.req.error_name) |name| allocator.free(name);
        self.req.error_name = null;
        self.req.error_fallback_len = 0;
        self.d.releaseDecoded();
        self.req.predecoded = &.{};
        allocator.free(self.pix);
        allocator.free(self.vids);
        allocator.free(self.order);
        self.pix = &.{};
        self.vids = &.{};
        self.order = &.{};
    }
};

pub fn createMediaEncode(ctx: EncodeContext, target: EncodeTarget, d: *DeferredMedia, consumed_rows: usize, steps: EncodeSteps) anyerror!*mt.MediaEncodeHandle {
    const impl = try ctx.allocator.create(MediaEncode);
    errdefer ctx.allocator.destroy(impl);
    impl.* = try MediaEncode.begin(ctx, target, d, consumed_rows, steps);
    return @ptrCast(impl);
}

pub fn mediaEncodeStepsLeft(handle: *const mt.MediaEncodeHandle) u32 {
    const impl: *const MediaEncode = @ptrCast(@alignCast(handle));
    return impl.stepsLeft();
}

pub fn mediaEncodeStep(handle: *mt.MediaEncodeHandle) EncodeStep {
    const impl: *MediaEncode = @ptrCast(@alignCast(handle));
    return impl.step();
}

pub fn mediaEncodeFinish(handle: *mt.MediaEncodeHandle, refusal: *?MediaRefusal) anyerror!EncodedMedia {
    const impl: *MediaEncode = @ptrCast(@alignCast(handle));
    return impl.finish(refusal);
}

pub fn destroyMediaEncode(handle: *mt.MediaEncodeHandle) void {
    const impl: *MediaEncode = @ptrCast(@alignCast(handle));
    const allocator = impl.ctx.allocator;
    impl.end();
    allocator.destroy(impl);
}

/// `MediaEncode` in one piece.
pub fn encodeMediaAfterRestore(sch: anytype, model: anytype, d: *DeferredMedia, consumed_rows: usize, steps: EncodeSteps, refusal: *?MediaRefusal) !EncodedMedia {
    var encode = try MediaEncode.begin(sch, model, d, consumed_rows, steps);
    defer encode.end();
    while (encode.step() == .more) {}
    return encode.finish(refusal);
}

/// Tests only: stands in for the tower on one image block.
pub var vision_block_test_hook: ?*const fn (VisionImagePixels) anyerror!mlx.mlx_array = null;
/// Tests only: stands in for the tower on one temporal-patch group of a video (`grid_t` 1).
pub var video_group_test_hook: ?*const fn (VisionVideoPixels) anyerror!mlx.mlx_array = null;
/// Tests only: enables `VisionEncoder.emb_cache` alongside tower hooks for integrated `EncodeRun` cache tests.
pub var vision_cache_test_allow: bool = false;

/// Phase A4: pixel data for a single image, decoded by the connection
/// thread (CPU only — stb_image / pure-Zig WebP). The inference thread wraps this
/// in an `mlx_array` via `mlx_array_new_data` and runs the vision encoder.
pub const VisionImagePixels = struct {
    /// Raw bytes holding float32 pixel data. Qwen3-VL:
    /// merge-order pixel_values (N × C·tps·ps·ps × 4). Borrowed; must outlive the
    /// encode.
    pixels: []const u8,
    width: u32,
    height: u32,
    /// Qwen3-VL only: full patch grid. Selects QwenVision.
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    /// `pixels` is still the encoded file; the encode decodes it (`ImageDecodeWindow`).
    undecoded: bool = false,
};

/// Qwen3-VL video: pre-patchified pixel_values for ALL `grid_t` temporal-patch
/// groups, concatenated (see `vision_common.buildPixelValuesVideo`). Borrowed;
/// must outlive the encode.
pub const VisionVideoPixels = struct {
    pixels: []const u8,
    grid_t: u32,
    grid_h: u32,
    grid_w: u32,
};

/// One vision encode, run by `runVisionEncode` on the inference thread (`encodeMediaAfterRestore`). Ownership of
/// `result` transfers to the caller on success.
pub const VisionEncodeRequest = struct {
    /// Target model view whose `vision_encoder` services this request.
    model: EncodeTarget,
    /// Per-image float32 CHW pixel buffers. Borrowed; must outlive the call.
    images: []const VisionImagePixels,
    /// Pixels decoded while keying `images`, parallel to it; entries present skip the file decode.
    predecoded: []const ?chat_mod.ImageData = &.{},
    /// Per-video pre-patchified pixel buffers. Borrowed; must outlive the call.
    videos: []const VisionVideoPixels = &.{},
    /// Audio: per-clip raw float32-LE 16 kHz mono sample buffers. Borrowed; must outlive the call.
    audio: []const []const u8 = &.{},
    /// The prompt order of the image and video blocks (each kind in its own
    /// list order); empty means every image, then every video.
    order: []const chat_mod.MediaPart.Kind = &.{},
    /// Output: encoded embedding tensor on success. Ownership transfers to the caller.
    result: ?mlx.mlx_array = null,
    /// Output: number of vision / video soft tokens in `result`.
    n_vision_tokens: usize = 0,
    n_video_tokens: usize = 0,
    /// `request_media.visionEncodeBill` of this request; 0 = unbilled.
    bill_bytes: u64 = 0,
    /// Output: what the GPU had left when `vision_headroom_error` refused the encode.
    available_bytes: u64 = 0,
    /// Output: error name on failure. Owned by `allocator`; caller frees.
    error_name: ?[]const u8 = null,
    /// Inline fallback buffer used if `allocator.dupe` fails under OOM so critical error names
    /// (`OutOfMemory`, `Cancelled`, `TransientCapExceeded`) are never dropped.
    error_buf: [64]u8 = undefined,
    error_fallback_len: usize = 0,
    /// Output: which image (an index into `images`) `image_undecodable_error` names.
    failed_image: usize = 0,
    /// Output: number of images fulfilled from the per-model host-RAM vision embedding cache.
    cached_images: usize = 0,
    /// Output: time spent decoding `undecoded` images.
    decode_ns: u64 = 0,
    steps: EncodeSteps = .{},
    /// Done flag (under done_mu).
    done: bool = false,
    allocator: std.mem.Allocator,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,

    pub fn errorName(self: *const VisionEncodeRequest) ?[]const u8 {
        if (self.error_name) |name| return name;
        if (self.error_fallback_len > 0) return self.error_buf[0..self.error_fallback_len];
        return null;
    }
};

fn estimatedDecodedPatchBytes(src: VisionImagePixels, config: ?*const model_mod.ModelConfig) u64 {
    if (!src.undecoded) return 0;
    if (src.grid_h > 0 and src.grid_w > 0) {
        const patch: u64 = if (config) |c| @max(c.qv_patch, 1) else 16;
        const tps: u64 = if (config) |c| @max(c.qv_temporal_patch, 1) else 2;
        const patch_bytes: u64 = 3 * tps * patch * patch * 4;
        return @as(u64, src.grid_h) * src.grid_w * patch_bytes;
    }
    return @as(u64, src.width) * src.height * 12;
}

/// Whether every undecoded image decodes inside one `ImageDecodeWindow`, the only case keying keeps its pixels.
pub fn singleDecodeWindow(images: []const VisionImagePixels, config: ?*const model_mod.ModelConfig) bool {
    var first_undecoded: ?usize = null;
    var last_undecoded: usize = 0;
    for (images, 0..) |im, i| {
        if (im.undecoded) {
            if (first_undecoded == null) first_undecoded = i;
            last_undecoded = i;
        }
    }
    const from = first_undecoded orelse return false;
    const end = last_undecoded + 1;
    if (end - from > decode_workers) return false;
    var bytes: u64 = 0;
    for (images[from..end], 0..) |im, i| {
        const need = estimatedDecodedPatchBytes(im, config);
        if (i > 0 and bytes +| need > decode_window_max_bytes) return false;
        bytes +|= need;
    }
    return true;
}

/// An `undecoded` image's file to its pixels; null cannot decode.
pub const ImageDecodeFn = media_state.VisionImageDecodeFn;

/// Decodes the `undecoded` images of a request `decode_workers` at a time, one thread each, and frees
/// each decoded image once its reader (the media key, the tower call) is done with it: a request of
/// many screenshots never holds more than a window of decoded patches.
pub const ImageDecodeWindow = struct {
    allocator: std.mem.Allocator,
    config: ?*const model_mod.ModelConfig,
    decode: ?ImageDecodeFn,
    images: []const VisionImagePixels,
    emb_cache: ?*const vision_emb_cache.VisionEmbCache = null,
    predecoded: []const ?chat_mod.ImageData = &.{},
    first: usize = 0,
    len: usize = 0,
    slots: [decode_workers]?chat_mod.ImageData = @splat(null),
    skipped: [decode_workers]bool = @splat(false),
    keep: bool = false,
    decode_ns: u64 = 0,
    /// The index of the image `view` last failed to decode.
    failed: usize = 0,

    fn nowNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    const Pool = struct {
        // Contended work-stealing cursor (`fetchAdd` across decode workers), isolated ahead of
        // the aligned `window` sentinel so Zig's descending-alignment layout keeps them disjoint.
        next: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
        window: *ImageDecodeWindow align(std.atomic.cache_line),

        fn work(self: *Pool) void {
            const w = self.window;
            const decode = w.decode orelse return;
            const config = w.config orelse return;
            while (true) {
                const i = self.next.fetchAdd(1, .monotonic);
                if (i >= w.len) return;
                const src = w.images[w.first + i];
                if (src.undecoded) {
                    if (w.first + i < w.predecoded.len and w.predecoded[w.first + i] != null) continue;
                    if (w.emb_cache) |c| if (src.grid_h > 0 and src.grid_w > 0 and c.contains(vision_emb_cache.keyEncoded(src.grid_h, src.grid_w, src.pixels))) {
                        w.skipped[i] = true;
                        continue;
                    };
                    w.slots[i] = media_state.VisionHooks.callImageDecode(decode, w.allocator, src.pixels, config);
                }
            }
        }
    };

    fn refill(self: *ImageDecodeWindow, from: usize) void {
        const started = nowNs();
        self.deinit();
        self.first = from;
        self.skipped = @splat(false);
        const max_len = @min(decode_workers, self.images.len - from);
        var window_len: usize = 0;
        var window_bytes: u64 = 0;
        while (window_len < max_len) : (window_len += 1) {
            const idx = from + window_len;
            const need = if (idx < self.predecoded.len and self.predecoded[idx] != null)
                0
            else
                estimatedDecodedPatchBytes(self.images[idx], self.config);
            if (window_len > 0 and window_bytes +| need > decode_window_max_bytes) break;
            window_bytes +|= need;
        }
        self.len = window_len;
        var pool = Pool{ .window = self };
        var threads: [decode_workers - 1]std.Thread = undefined;
        var n_threads: usize = 0;
        for (0..self.len - 1) |_| {
            threads[n_threads] = std.Thread.spawn(.{}, Pool.work, .{&pool}) catch break;
            n_threads += 1;
        }
        pool.work();
        for (threads[0..n_threads]) |t| t.join();
        self.decode_ns += nowNs() - started;
    }

    /// The pixels of `images[index]`, decoding its window when it is not in the current one. Null when
    /// the file does not decode.
    pub fn view(self: *ImageDecodeWindow, index: usize) ?VisionImagePixels {
        const src = self.images[index];
        if (!src.undecoded) return src;
        if (index < self.predecoded.len) if (self.predecoded[index]) |img| {
            return .{ .pixels = img.pixels, .width = img.width, .height = img.height, .grid_h = img.grid_h, .grid_w = img.grid_w };
        };
        if (index < self.first or index >= self.first + self.len) self.refill(index);
        const slot_idx = index - self.first;
        if (self.slots[slot_idx] == null and self.skipped[slot_idx]) {
            self.skipped[slot_idx] = false;
            const started = nowNs();
            if (self.decode) |decode| if (self.config) |config| {
                self.slots[slot_idx] = media_state.VisionHooks.callImageDecode(decode, self.allocator, src.pixels, config);
            };
            self.decode_ns += nowNs() - started;
        }
        const img = self.slots[slot_idx] orelse {
            self.failed = index;
            return null;
        };
        return .{ .pixels = img.pixels, .width = img.width, .height = img.height, .grid_h = img.grid_h, .grid_w = img.grid_w };
    }

    pub fn release(self: *ImageDecodeWindow, index: usize) void {
        if (self.keep) return;
        if (index < self.first or index >= self.first + self.len) return;
        const slot = &self.slots[index - self.first];
        if (slot.*) |img| self.allocator.free(img.pixels);
        slot.* = null;
    }

    /// True when at least one decoded slot is currently held in the window.
    pub fn hasKept(self: *const ImageDecodeWindow) bool {
        for (self.slots[0..self.len]) |slot| {
            if (slot != null) return true;
        }
        return false;
    }

    /// Total decoded pixel bytes currently held in the window's live slots.
    pub fn keptBytes(self: *const ImageDecodeWindow) u64 {
        var total: u64 = 0;
        for (self.slots[0..self.len]) |slot| {
            if (slot) |img| total +|= img.pixels.len;
        }
        return total;
    }

    /// Transfers a kept single window's decoded pixels to the caller, indexed parallel to `images`.
    pub fn takeAll(self: *ImageDecodeWindow, allocator: std.mem.Allocator) ![]?chat_mod.ImageData {
        std.debug.assert(self.keep);
        std.debug.assert(self.first + self.len <= self.images.len);
        if (!self.hasKept()) {
            self.len = 0;
            return &.{};
        }
        const out = try allocator.alloc(?chat_mod.ImageData, self.images.len);
        @memset(out, null);
        for (0..self.len) |i| {
            out[self.first + i] = self.slots[i];
            self.slots[i] = null;
        }
        self.len = 0;
        return out;
    }

    pub fn deinit(self: *ImageDecodeWindow) void {
        for (&self.slots) |*slot| {
            if (slot.*) |img| self.allocator.free(img.pixels);
            slot.* = null;
        }
        self.skipped = @splat(false);
        self.len = 0;
    }
};

/// One image through the tower: a patch-grid ViT takes pixel_values [N, feat]
/// and yields [1, N/merge², hidden].
fn encodeImageBlock(vision_enc: *VisionEncoder, img: VisionImagePixels) !mlx.mlx_array {
    if (@import("build_options").test_seams) if (vision_block_test_hook) |hook| return hook(img);
    if (img.grid_h > 0) {
        const n: usize = @as(usize, img.grid_h) * img.grid_w;
        const feat: usize = (img.pixels.len / 4) / n;
        const shape = [_]c_int{ @intCast(n), @intCast(feat) };
        const pixel_arr = blk: {
            const host = mlx.engine.enter(vision_enc.s);
            defer host.end();
            break :blk try mlx.newData(img.pixels.ptr, &shape, .float32);
        };
        defer _ = mlx.mlx_array_free(pixel_arr);
        return vision_enc.forwardPatches(pixel_arr, img.grid_h, img.grid_w);
    }
    return error.NoPatchGridEncoder;
}

/// Temporal-patch group `t` of a video through the tower. A group never attends to another (`cu_seqlens` cut at
/// group edges), so the groups' rows joined in order are the whole video's, and only one group's patches are uploaded.
fn encodeVideoGroup(vision_enc: *VisionEncoder, vid: VisionVideoPixels, t: u32) !mlx.mlx_array {
    const bytes = vid.pixels.len / vid.grid_t;
    const group = VisionVideoPixels{ .pixels = vid.pixels[t * bytes ..][0..bytes], .grid_t = 1, .grid_h = vid.grid_h, .grid_w = vid.grid_w };
    if (@import("build_options").test_seams) if (video_group_test_hook) |hook| return hook(group);
    const n: usize = @as(usize, group.grid_h) * group.grid_w;
    const shape = [_]c_int{ @intCast(n), @intCast((bytes / 4) / n) };
    const pixel_arr = blk: {
        const host = mlx.engine.enter(vision_enc.s);
        defer host.end();
        break :blk try mlx.newData(group.pixels.ptr, &shape, .float32);
    };
    defer _ = mlx.mlx_array_free(pixel_arr);
    return vision_enc.forwardVideoPatches(pixel_arr, 1, group.grid_h, group.grid_w);
}

/// One vision encode as a cursor on the inference thread: each `step(req)` encodes one image or one temporal-patch
/// group of a video inside the encode's bill phase, and the step that says `.done` has set `req.result` or
/// `req.error_name`. Holds no pointer back to `req`, so enclosing structs (`MediaEncode`) are trivially relocatable.
pub const EncodeRun = struct {
    ctx: EncodeContext,
    /// Soft tokens so far: images and videos in prompt `order`, so the single splice channel scatters them in the
    /// order of the placeholder rows.
    emb_parts: std.ArrayList(mlx.mlx_array) = .empty,
    window: ImageDecodeWindow,
    /// A tower that writes the request's rows into the request's own buffer takes it sized from every image's grid,
    /// and writes each image into it in turn: no image's rows are joined after.
    media: ?mlx.mlx_array = null,
    uses_media: bool = false,
    total_media_rows: usize = 0,
    media_row: usize = 0,
    /// Active RAII dynamic-attach lease held while this `EncodeRun` uses `vision_enc`.
    tower_lease: ?vision_mod.TowerLease = null,
    /// Effective bill persisted across steps (`req.bill_bytes` plus `vision_attach_bytes` when dynamic).
    effective_bill: u64 = 0,
    n_vision: usize = 0,
    n_video: usize = 0,
    cached_images: usize = 0,
    next_image: usize = 0,
    next_video: usize = 0,
    /// The video frame group the next step encodes, inside the block at the cursor.
    group: u32 = 0,
    state: enum { opening, stepping, over } = .opening,

    pub const Step = EncodeStep;

    pub fn begin(sch: anytype, req: *const VisionEncodeRequest) EncodeRun {
        const ctx = EncodeContext.from(sch);
        const hooked = @import("build_options").test_seams and (vision_block_test_hook != null or video_group_test_hook != null);
        const allow_cache = !hooked or (@import("build_options").test_seams and vision_cache_test_allow);
        const emb_cache: ?*const vision_emb_cache.VisionEmbCache = if (allow_cache)
            if (req.model.vision_encoder) |ve| &@as(*const VisionEncoder, @ptrCast(@alignCast(ve))).emb_cache else null
        else
            null;
        return .{ .ctx = ctx, .window = .{ .allocator = req.allocator, .config = req.model.config, .decode = ctx.vision.image_decode, .images = req.images, .emb_cache = emb_cache, .predecoded = req.predecoded } };
    }

    fn releaseTowerLease(self: *EncodeRun) void {
        if (self.tower_lease) |*lease| {
            lease.release();
            self.tower_lease = null;
        }
    }

    /// Ensures the vision tower is attached for this `EncodeRun` (acquiring an RAII `TowerLease` once).
    /// Idempotent across steps; guarantees `vision_enc.activeTower() != null` unless running under a unit-test hook.
    fn ensureTowerAttached(self: *EncodeRun, vision_enc: *VisionEncoder, hooked: bool) !void {
        const allow_dyn = !hooked or (@import("build_options").test_seams and vision_cache_test_allow);
        if (self.tower_lease == null) {
            if (allow_dyn and vision_enc.isDynamic()) {
                self.tower_lease = try vision_enc.acquireTower();
            } else if (!hooked) {
                self.tower_lease = try vision_enc.acquireTower();
            }
        }
        if (!hooked and vision_enc.activeTower() == null) return error.VisionEncoderNotLoaded;
    }

    pub fn end(self: *EncodeRun, req: *VisionEncodeRequest) void {
        const turn = arch_serve.turnFor(req.model.handle, req.model.config);
        defer turn.end();
        for (self.emb_parts.items) |e| freeVisionArray(e);
        self.emb_parts.deinit(req.allocator);
        self.emb_parts = .empty;
        if (self.media) |md| freeVisionArray(md);
        self.media = null;
        self.window.deinit();
        self.releaseTowerLease();
        self.state = .over;
    }

    fn fail(self: *EncodeRun, req: *VisionEncodeRequest, name: []const u8) Step {
        for (self.emb_parts.items) |e| freeVisionArray(e);
        self.emb_parts.clearRetainingCapacity();
        if (self.media) |md| freeVisionArray(md);
        self.media = null;
        self.window.deinit();
        self.releaseTowerLease();
        finishVisionRequest(self.ctx, req, name);
        self.state = .over;
        return .done;
    }

    pub fn step(self: *EncodeRun, req: *VisionEncodeRequest) Step {
        if (self.state == .over) return .done;
        const turn = arch_serve.turnFor(req.model.handle, req.model.config);
        defer turn.end();
        if (req.steps.cancel) |c| if (c.load(.acquire)) return self.fail(req, encode_cancelled_error);
        const vision_enc_raw = req.model.vision_encoder orelse return self.fail(req, "VisionEncoderNotLoaded");
        const vision_enc: *VisionEncoder = @ptrCast(@alignCast(vision_enc_raw));
        // A test's hook stands in for the encoder, whose handle it never reads.
        const hooked = @import("build_options").test_seams and (vision_block_test_hook != null or video_group_test_hook != null);
        if (self.state == .opening) {
            if (req.images.len == 0 and req.videos.len == 0 and req.audio.len == 0) return self.fail(req, "EmptyImages");
            // When the dynamic tower is already attached (interleaved multi-slot encode), live GPU headroom
            // (`available_fn`) already deducts it; only charge `vision_attach_bytes` when detached.
            const allow_dyn_check = !hooked or (@import("build_options").test_seams and vision_cache_test_allow);
            const already_attached = allow_dyn_check and vision_enc.isAttached();
            const extra_attach: u64 = if (req.model.config) |cfg|
                if (cfg.vision_dynamic and !already_attached) cfg.vision_attach_bytes else 0
            else
                0;
            self.effective_bill = req.bill_bytes +| extra_attach;
            if (self.effective_bill > 0) if (self.ctx.vision.encode_available) |available_fn| if (req.model.config) |cfg| if (cfg.static_ledger == null) {
                const available = available_fn(cfg);
                if (self.effective_bill > available) {
                    req.available_bytes = available;
                    return self.fail(req, vision_headroom_error);
                }
            };
            if (req.order.len > 0 and req.order.len != req.images.len + req.videos.len) return self.fail(req, "MediaOrderMismatch");
        }
        if (req.model.config) |cfg| arch_serve.enterVision(self.effective_bill, cfg);
        defer if (req.model.config) |cfg| arch_serve.leaveVision(cfg);
        if (self.state == .opening) {
            self.state = .stepping;
            if (!hooked and vision_enc.writesMedia()) {
                const cfg = req.model.config orelse return self.fail(req, "VisionEncoderNotLoaded");
                if (req.model.handle == null) return self.fail(req, "VisionEncoderNotLoaded");
                if (req.audio.len > 0 or (req.videos.len > 0 and !vision_enc.supportsVideo())) return self.fail(req, "NoVideoEncoder");
                const merge = arch_media.preproc(cfg).merge;
                var rows: usize = 0;
                for (req.images) |img| rows += arch_media.imageRows(cfg, merge, img.grid_h, img.grid_w);
                for (req.videos) |vid| rows += @as(usize, vid.grid_t) * arch_media.imageRows(cfg, merge, vid.grid_h, vid.grid_w);
                self.uses_media = true;
                self.total_media_rows = rows;
                // Resident towers allocate `media` up front; dynamic towers allocate lazily on first cache hit
                // (from cached dtype/out_dim with 0 attach) or on first cache miss (after `ensureTowerAttached`).
                if (!vision_enc.isDynamic()) {
                    const tw = vision_enc.activeTower() orelse return self.fail(req, "VisionEncoderNotLoaded");
                    self.media = tw.makeMedia(rows) catch |err| return self.fail(req, mlx.settledErrorName(err));
                }
            }
        }
        const block = self.next_image + self.next_video;
        if (block < req.images.len + req.videos.len) {
            const is_image = if (req.order.len > 0) req.order[block] == .image else block < req.images.len;
            if ((is_image and self.next_image == req.images.len) or (!is_image and self.next_video == req.videos.len)) return self.fail(req, "MediaOrderMismatch");
            // A step is an image, or one temporal-patch group of a video.
            const n_groups: u32 = if (is_image) 1 else req.videos[self.next_video].grid_t;
            if (self.group < n_groups) {
                if (self.encodeStep(req, vision_enc, is_image)) |name| return self.fail(req, name);
                self.group += 1;
            }
            if (self.group >= n_groups) {
                self.group = 0;
                if (is_image) self.next_image += 1 else self.next_video += 1;
            }
            if (self.next_image + self.next_video < req.images.len + req.videos.len) return .more;
        }
        self.state = .over;
        self.releaseTowerLease();
        if (self.media) |md| {
            self.media = null;
            self.finishWith(req, md);
            return .done;
        }
        if (self.emb_parts.items.len == 0) return self.fail(req, "EmptyImages");

        // Single modality/clip: pass through. Multiple: concatenate along token dim.
        var combined: mlx.mlx_array = undefined;
        if (self.emb_parts.items.len == 1) {
            combined = self.emb_parts.items[0];
            self.emb_parts.clearRetainingCapacity();
        } else {
            const host = mlx.engine.enter(vision_enc.s);
            defer host.end();
            const cat_vec = mlx.mlx_vector_array_new_data(self.emb_parts.items.ptr, self.emb_parts.items.len);
            defer _ = mlx.mlx_vector_array_free(cat_vec);
            combined = mlx.mlx_array_new();
            if (mlx.mlx_concatenate_axis(&combined, cat_vec, 1, vision_enc.s) != 0) {
                _ = mlx.mlx_array_free(combined);
                const settled = mlx.settledErrorName(error.TensorError);
                return self.fail(req, if (std.mem.eql(u8, settled, "TensorError")) "ConcatenateFailed" else settled);
            }
            for (self.emb_parts.items) |e| freeVisionArray(e);
            self.emb_parts.clearRetainingCapacity();
        }
        self.finishWith(req, combined);
        return .done;
    }

    fn embCacheInsertCap(cache: *const vision_emb_cache.VisionEmbCache, config: ?*const ModelConfig) u64 {
        if (config) |cfg| {
            if (cfg.static_ledger) |l| return @min(cache.max_bytes, cache.total_bytes +| l.room());
        }
        return cache.max_bytes;
    }

    fn syncLedgerParkedDelta(config: ?*const ModelConfig, before_bytes: u64, after_bytes: u64) void {
        if (after_bytes == before_bytes) return;
        const cfg = config orelse return;
        const l = cfg.static_ledger orelse return;
        // Host RAM: `.parked_host`, never `.parked`, so the cache does not shrink the load's GPU `unseen`.
        const prev_parked = l.of(.parked_host);
        const next_parked = if (after_bytes >= before_bytes)
            prev_parked +| (after_bytes - before_bytes)
        else
            prev_parked -| (before_bytes - after_bytes);
        if (l.setLine(.parked_host, next_parked)) l.publish();
    }

    fn cachePutOwned(
        cache: *vision_emb_cache.VisionEmbCache,
        config: ?*const ModelConfig,
        key: vision_emb_cache.Key,
        rows: u32,
        out_dim: u32,
        dtype_raw: u32,
        owned_bytes: []u8,
    ) void {
        const before = cache.total_bytes;
        if (config) |cfg| {
            if (cfg.static_ledger) |l| {
                cache.putOwnedWithinRoom(key, rows, out_dim, dtype_raw, owned_bytes, l.room());
                syncLedgerParkedDelta(config, before, cache.total_bytes);
                return;
            }
        }
        cache.putOwned(key, rows, out_dim, dtype_raw, owned_bytes);
    }

    fn cachePutCopy(
        cache: *vision_emb_cache.VisionEmbCache,
        config: ?*const ModelConfig,
        key: vision_emb_cache.Key,
        rows: u32,
        out_dim: u32,
        dtype_raw: u32,
        src_bytes: []const u8,
    ) void {
        const before = cache.total_bytes;
        if (config) |cfg| {
            if (cfg.static_ledger) |l| {
                cache.putCopyWithinRoom(key, rows, out_dim, dtype_raw, src_bytes, l.room());
                syncLedgerParkedDelta(config, before, cache.total_bytes);
                return;
            }
        }
        cache.putCopy(key, rows, out_dim, dtype_raw, src_bytes);
    }

    fn cacheMlxArray(cache: *vision_emb_cache.VisionEmbCache, config: ?*const ModelConfig, key: vision_emb_cache.Key, emb: mlx.mlx_array, rows: usize) !void {
        const max_insert = embCacheInsertCap(cache, config);
        if (max_insert == 0 or rows == 0) return;
        const rows_u32 = std.math.cast(u32, rows) orelse return;
        if (mlx.engine.isOurs(emb)) {
            if (try encode_media.readRowsBytes(cache.allocator, emb, 0, rows, max_insert)) |r| {
                cachePutOwned(cache, config, key, rows_u32, r.out_dim, r.dtype_raw, r.bytes);
            }
            return;
        }
        const sh = mlx.getShape(emb);
        if (sh.len != 3 or sh[0] != 1 or sh[1] != @as(c_int, @intCast(rows_u32)) or sh[2] <= 0) return;
        const out_dim: usize = @intCast(sh[2]);
        const out_dim_u32 = std.math.cast(u32, out_dim) orelse return;
        const dt = mlx.mlx_array_dtype(emb);
        const eb: usize = switch (dt) {
            .float32 => @sizeOf(f32),
            .bfloat16, .float16 => 2,
            else => return,
        };
        const n_elems = std.math.mul(usize, rows, out_dim) catch return;
        const len = std.math.mul(usize, n_elems, eb) catch return;
        if (len == 0 or len > max_insert) return;
        if (mlx.mlx_array_eval(emb) != 0) return error.TensorError;
        const st = mlx.mlx_array_strides(emb);
        if (st[2] != 1 or (rows > 1 and st[1] != out_dim)) return;
        const ptr: ?[*]const u8 = switch (dt) {
            .float32 => if (mlx.mlx_array_data_float32(emb)) |p| @ptrCast(p) else null,
            .bfloat16 => if (mlx.mlx_array_data_bfloat16(emb)) |p| @ptrCast(p) else null,
            .float16 => if (mlx.mlx_array_data_float16(emb)) |p| @ptrCast(p) else null,
            else => null,
        };
        if (ptr) |p| cachePutCopy(cache, config, key, rows_u32, out_dim_u32, @intCast(@backingInt(dt)), p[0..len]);
    }

    fn applyCachedImage(self: *EncodeRun, req: *VisionEncodeRequest, vision_enc: *VisionEncoder, hit: vision_emb_cache.CachedImage, expected_rows: ?usize) !bool {
        if (self.uses_media) {
            const rows = expected_rows orelse return false;
            if (hit.rows != rows) return false;
            if (self.media == null) {
                const dt_raw = std.math.cast(c_int, hit.dtype_raw) orelse return false;
                const dt = std.enums.fromInt(mlx.mlx_dtype, dt_raw) orelse return false;
                self.media = try encode_media.makeMedia(hit.out_dim, self.total_media_rows, dt);
            }
            if (!try encode_media.writeRowsBytes(self.media.?, self.media_row, rows, hit.out_dim, hit.dtype_raw, hit.bytes)) return false;
            self.media_row += rows;
            self.n_vision += rows;
            self.cached_images += 1;
            return true;
        }
        const dt_raw = std.math.cast(c_int, hit.dtype_raw) orelse return false;
        const dt = std.enums.fromInt(mlx.mlx_dtype, dt_raw) orelse return false;
        const eb: usize = switch (dt) {
            .float32 => @sizeOf(f32),
            .bfloat16, .float16 => 2,
            else => return false,
        };
        const n_elems = std.math.mul(usize, hit.rows, hit.out_dim) catch return false;
        const expected_bytes = std.math.mul(usize, n_elems, eb) catch return false;
        if (hit.bytes.len != expected_bytes) return false;
        const shape = [_]c_int{ 1, @intCast(hit.rows), @intCast(hit.out_dim) };
        const emb = blk: {
            const host = mlx.engine.enter(vision_enc.s);
            defer host.end();
            break :blk try mlx.newData(hit.bytes.ptr, &shape, dt);
        };
        self.emb_parts.append(req.allocator, emb) catch |err| {
            freeVisionArray(emb);
            return err;
        };
        self.n_vision += hit.rows;
        self.cached_images += 1;
        return true;
    }

    /// Encodes the image or frame group at the cursor; the failure's name, or null.
    fn encodeStep(self: *EncodeRun, req: *VisionEncodeRequest, vision_enc: *VisionEncoder, is_image: bool) ?[]const u8 {
        const hooked = @import("build_options").test_seams and (vision_block_test_hook != null or video_group_test_hook != null);
        const allow_cache = !hooked or (@import("build_options").test_seams and vision_cache_test_allow);
        var image_cache_key: ?vision_emb_cache.Key = null;
        var raw_digest: ?u64 = null;
        const emb = (if (is_image) blk: {
            const im = req.images[self.next_image];
            const raw_key: ?vision_emb_cache.Key = if (allow_cache and vision_enc.emb_cache.max_bytes > 0 and im.undecoded and im.grid_h > 0 and im.grid_w > 0)
                vision_emb_cache.keyEncoded(im.grid_h, im.grid_w, im.pixels)
            else
                null;
            if (raw_key) |rk| {
                const expected_rows: ?usize = if (self.uses_media)
                    arch_media.imageRows(req.model.config.?, arch_media.preproc(req.model.config.?).merge, im.grid_h, im.grid_w)
                else
                    null;
                if (vision_enc.emb_cache.get(rk)) |hit| {
                    const applied = self.applyCachedImage(req, vision_enc, hit, expected_rows) catch |err| return mlx.settledErrorName(err);
                    if (applied) {
                        self.window.release(self.next_image);
                        return null;
                    }
                }
            }
            defer req.decode_ns = self.window.decode_ns;
            const px = self.window.view(self.next_image) orelse {
                req.failed_image = self.next_image;
                return image_undecodable_error;
            };
            defer self.window.release(self.next_image);
            if (raw_key != null and px.grid_h == im.grid_h and px.grid_w == im.grid_w) {
                raw_digest = vision_emb_cache.imageDigest(px.width, px.height, px.grid_h, px.grid_w, px.pixels);
            }
            if (allow_cache and vision_enc.emb_cache.max_bytes > 0) {
                const use_raw = raw_key != null and px.grid_h == im.grid_h and px.grid_w == im.grid_w;
                const key = if (use_raw) raw_key.? else vision_emb_cache.keyDecoded(px.grid_h, px.grid_w, px.pixels);
                image_cache_key = key;
                if (!use_raw) {
                    const expected_rows: ?usize = if (self.uses_media)
                        arch_media.imageRows(req.model.config.?, arch_media.preproc(req.model.config.?).merge, px.grid_h, px.grid_w)
                    else
                        null;
                    if (vision_enc.emb_cache.get(key)) |hit| {
                        const applied = self.applyCachedImage(req, vision_enc, hit, expected_rows) catch |err| return mlx.settledErrorName(err);
                        if (applied) return null;
                    }
                }
            }
            self.ensureTowerAttached(vision_enc, hooked) catch |err| return mlx.settledErrorName(err);
            if (self.uses_media) {
                const tw = vision_enc.activeTower() orelse return "VisionEncoderNotLoaded";
                if (self.media == null) {
                    self.media = tw.makeMedia(self.total_media_rows) catch |err| return mlx.settledErrorName(err);
                }
                const md = &self.media.?;
                const rows = arch_media.imageRows(req.model.config.?, arch_media.preproc(req.model.config.?).merge, px.grid_h, px.grid_w);
                tw.encodeInto(arch_serve.trunk(req.model.handle.?), md, self.media_row, px.pixels, px.grid_h, px.grid_w) catch |err| return mlx.settledErrorName(err);
                if (image_cache_key) |key| {
                    if (std.math.cast(u32, rows)) |rows_u32| {
                        const max_insert = embCacheInsertCap(&vision_enc.emb_cache, req.model.config);
                        if (max_insert > 0) {
                            if (encode_media.readRowsBytes(vision_enc.emb_cache.allocator, md.*, self.media_row, rows, max_insert) catch |err| return mlx.settledErrorName(err)) |r| {
                                cachePutOwned(&vision_enc.emb_cache, req.model.config, key, rows_u32, r.out_dim, r.dtype_raw, r.bytes);
                                if (raw_digest) |digest| vision_enc.emb_cache.setDecodedDigest(key, digest);
                            }
                        }
                    }
                }
                self.media_row += rows;
                self.n_vision += rows;
                return null;
            }
            break :blk encodeImageBlock(vision_enc, px);
        } else blk: {
            const vid = req.videos[self.next_video];
            self.ensureTowerAttached(vision_enc, hooked) catch |err| return mlx.settledErrorName(err);
            if (self.uses_media) {
                const tw = vision_enc.activeTower() orelse return "VisionEncoderNotLoaded";
                if (self.media == null) {
                    self.media = tw.makeMedia(self.total_media_rows) catch |err| return mlx.settledErrorName(err);
                }
                const md = &self.media.?;
                const bytes = vid.pixels.len / vid.grid_t;
                const group_pixels = vid.pixels[self.group * bytes ..][0..bytes];
                const rows = arch_media.imageRows(req.model.config.?, arch_media.preproc(req.model.config.?).merge, vid.grid_h, vid.grid_w);
                tw.encodeInto(arch_serve.trunk(req.model.handle.?), md, self.media_row, group_pixels, vid.grid_h, vid.grid_w) catch |err| return mlx.settledErrorName(err);
                self.media_row += rows;
                self.n_video += rows;
                return null;
            }
            break :blk encodeVideoGroup(vision_enc, vid, self.group);
        }) catch |err| return mlx.settledErrorName(err);
        const rows: usize = @intCast(mlx.getShape(emb)[1]);
        if (is_image) {
            if (image_cache_key) |key| {
                cacheMlxArray(&vision_enc.emb_cache, req.model.config, key, emb, rows) catch |err| {
                    freeVisionArray(emb);
                    return mlx.settledErrorName(err);
                };
                if (raw_digest) |digest| vision_enc.emb_cache.setDecodedDigest(key, digest);
            }
            self.n_vision += rows;
        } else {
            self.n_video += rows;
        }
        self.emb_parts.append(req.allocator, emb) catch |err| {
            freeVisionArray(emb);
            return mlx.settledErrorName(err);
        };
        return null;
    }

    fn finishWith(self: *EncodeRun, req: *VisionEncodeRequest, result: mlx.mlx_array) void {
        req.done_mu.lockUncancelable(self.ctx.io);
        defer req.done_mu.unlock(self.ctx.io);
        req.result = result;
        req.n_vision_tokens = self.n_vision;
        req.n_video_tokens = self.n_video;
        req.cached_images = self.cached_images;
        req.done = true;
        req.done_cond.broadcast(self.ctx.io);
    }
};

/// Encode one or more images on the inference thread into `req.result`, in one piece. On error, sets `req.error_name`.
pub fn runVisionEncode(sch: anytype, req: *VisionEncodeRequest) void {
    var run = EncodeRun.begin(sch, req);
    defer run.end(req);
    while (run.step(req) == .more) {}
}

fn finishVisionRequest(ctx: EncodeContext, req: *VisionEncodeRequest, err_name: []const u8) void {
    req.done_mu.lockUncancelable(ctx.io);
    defer req.done_mu.unlock(ctx.io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = null;
    req.error_fallback_len = 0;
    if (req.allocator.dupe(u8, err_name)) |owned| {
        req.error_name = owned;
    } else |_| {
        const n = @min(err_name.len, req.error_buf.len);
        @memcpy(req.error_buf[0..n], err_name[0..n]);
        req.error_fallback_len = n;
    }
    req.done = true;
    req.done_cond.broadcast(ctx.io);
}

test "H-01: ImageDecodeWindow bounds concurrent decoded patch buffers for large grids" {
    const Probe = struct {
        var live = std.atomic.Value(isize).init(0);
        var peak = std.atomic.Value(isize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            const pixels = allocator.alloc(u8, 1) catch return null;
            pixels[0] = file[0];
            const now = live.fetchAdd(1, .monotonic) + 1;
            _ = peak.fetchMax(now, .monotonic);
            return .{ .pixels = pixels, .width = 1536, .height = 1536, .grid_h = 96, .grid_w = 96 };
        }
    };
    Probe.live.store(0, .monotonic);
    Probe.peak.store(0, .monotonic);
    const cfg = ModelConfig{ .qv_patch = 16, .qv_temporal_patch = 2 };
    const stub = [_]u8{1};
    var images: [decode_workers]VisionImagePixels = undefined;
    for (&images) |*im| im.* = .{ .pixels = &stub, .width = 1536, .height = 1536, .grid_h = 96, .grid_w = 96, .undecoded = true };
    var w = ImageDecodeWindow{
        .allocator = testing.allocator,
        .config = &cfg,
        .decode = media_state.VisionHooks.wrapImageDecode(Probe.decode),
        .images = &images,
    };
    defer w.deinit();
    for (0..images.len) |i| {
        const px = w.view(i) orelse return error.TestUnexpectedNull;
        try testing.expectEqual(@as(u32, 96), px.grid_h);
        w.release(i);
        _ = Probe.live.fetchSub(1, .monotonic);
    }
    // Each 96x96 Qwen patch grid holds ~56.6 MiB f32 patches: window must NOT hold all 8 (~453 MiB) at once.
    try testing.expect(Probe.peak.load(.monotonic) <= 2);
}

test "ImageDecodeWindow.Pool isolates work-stealing next cursor on its own cache line" {
    const cl = std.atomic.cache_line;

    try testing.expect(@alignOf(ImageDecodeWindow.Pool) >= cl);
    try testing.expect(@offsetOf(ImageDecodeWindow.Pool, "window") / cl != @offsetOf(ImageDecodeWindow.Pool, "next") / cl);
}

test "ImageDecodeWindow skips cached undecoded images and lazily decodes if evicted before view" {
    const Probe = struct {
        var decode_calls = std.atomic.Value(usize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decode_calls.fetchAdd(1, .monotonic);
            const pixels = allocator.dupe(u8, file) catch return null;
            return .{ .pixels = pixels, .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
        }
    };
    Probe.decode_calls.store(0, .monotonic);

    var cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 16);
    defer cache.deinit();
    const k1 = vision_emb_cache.keyEncoded(2, 2, "cached-img");
    const dummy_emb: [16]u8 = @splat(0);
    cache.putCopy(k1, 1, 4, @intCast(@backingInt(mlx.mlx_dtype.float32)), &dummy_emb);

    const cfg = ModelConfig{ .qv_patch = 16, .qv_temporal_patch = 2 };
    const images = [_]VisionImagePixels{
        .{ .pixels = "miss-img", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "cached-img", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    var w = ImageDecodeWindow{
        .allocator = testing.allocator,
        .config = &cfg,
        .decode = media_state.VisionHooks.wrapImageDecode(Probe.decode),
        .images = &images,
        .emb_cache = &cache,
    };
    defer w.deinit();

    // Viewing image 0 refills window [0..2], decoding image 0 while skipping cached image 1.
    const px0 = w.view(0) orelse return error.TestUnexpectedNull;
    try testing.expectEqualStrings("miss-img", px0.pixels);
    try testing.expectEqual(@as(usize, 1), Probe.decode_calls.load(.monotonic));
    w.release(0);

    // Evict k1 from cache before image 1 is viewed: view(1) must lazily decode instead of failing.
    cache.putCopy(vision_emb_cache.keyEncoded(2, 2, "evictor"), 1, 4, @intCast(@backingInt(mlx.mlx_dtype.float32)), &dummy_emb);
    try testing.expect(!cache.contains(k1));
    const px1 = w.view(1) orelse return error.TestUnexpectedNull;
    try testing.expectEqualStrings("cached-img", px1.pixels);
    try testing.expectEqual(@as(usize, 2), Probe.decode_calls.load(.monotonic));
    w.release(1);
}

test "ImageDecodeWindow.takeAll maps mixed decoded and undecoded images to exact indices" {
    const Probe = struct {
        var decode_calls = std.atomic.Value(usize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decode_calls.fetchAdd(1, .monotonic);
            const pixels = allocator.dupe(u8, file) catch return null;
            return .{ .pixels = pixels, .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
        }
    };
    Probe.decode_calls.store(0, .monotonic);
    const cfg = ModelConfig{ .qv_patch = 16, .qv_temporal_patch = 2 };

    // Leading decoded image, interleaved undecoded/decoded, and trailing decoded image.
    const images = [_]VisionImagePixels{
        .{ .pixels = "dec-0", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = false },
        .{ .pixels = "enc-1", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "dec-2", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = false },
        .{ .pixels = "enc-33", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "dec-4", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = false },
    };
    try testing.expect(singleDecodeWindow(&images, &cfg));

    var w = ImageDecodeWindow{
        .allocator = testing.allocator,
        .config = &cfg,
        .decode = media_state.VisionHooks.wrapImageDecode(Probe.decode),
        .images = &images,
        .keep = true,
    };
    defer w.deinit();

    // Before any undecoded image is viewed, takeAll handles len == 0 cleanly without panic or alloc.
    const empty = try w.takeAll(testing.allocator);
    try testing.expectEqual(@as(usize, 0), empty.len);

    for (images, 0..) |im, i| {
        const px = w.view(i) orelse return error.TestUnexpectedNull;
        try testing.expectEqualStrings(im.pixels, px.pixels);
        w.release(i);
    }
    try testing.expectEqual(@as(usize, 2), Probe.decode_calls.load(.monotonic));
    try testing.expect(w.hasKept());
    try testing.expectEqual(@as(u64, "enc-1".len + "enc-33".len), w.keptBytes());

    const taken = try w.takeAll(testing.allocator);
    defer mt.freeDecodedImages(testing.allocator, taken);
    try testing.expectEqual(images.len, taken.len);
    try testing.expect(taken[0] == null);
    try testing.expectEqualStrings("enc-1", taken[1].?.pixels);
    try testing.expect(taken[2] == null);
    try testing.expectEqualStrings("enc-33", taken[3].?.pixels);
    try testing.expect(taken[4] == null);
    try testing.expect(!w.hasKept());
    try testing.expectEqual(@as(u64, 0), w.keptBytes());

    // Span between first and last undecoded exceeding decode_workers is not a single window;
    // leading/trailing decoded images outside that span still fit one window.
    var wide_span: [decode_workers + 2]VisionImagePixels = @splat(.{ .pixels = "d", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = false });
    wide_span[1].undecoded = true;
    wide_span[decode_workers].undecoded = true; // span [1..decode_workers+1] == decode_workers
    try testing.expect(singleDecodeWindow(&wide_span, &cfg));
    wide_span[0].undecoded = true; // span [0..decode_workers+1] == decode_workers + 1
    try testing.expect(!singleDecodeWindow(&wide_span, &cfg));
}

test "EncodeRun with predecoded images still populates and hits VisionEmbCache cleanly" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;

    const Probe = struct {
        var img_calls: usize = 0;
        var decode_calls = std.atomic.Value(usize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decode_calls.fetchAdd(1, .monotonic);
            const px = allocator.dupe(u8, file) catch return null;
            return .{ .pixels = px, .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
        }
        fn imgTower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            img_calls += 1;
            const v: f32 = @floatFromInt(img.pixels[0]);
            const data = [_]f32{ v, v + 1, v + 2, v + 3 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.newData(&data, &[_]c_int{ 1, 1, 4 }, .float32);
        }
    };
    Probe.img_calls = 0;
    Probe.decode_calls.store(0, .monotonic);

    const sch = EncodeContext{
        .allocator = testing.allocator,
        .io = testing.io,
        .vision = .{ .image_decode = media_state.VisionHooks.wrapImageDecode(Probe.decode) },
    };
    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_patch = 16, .qv_temporal_patch = 2 };
    var encoder = VisionEncoder{
        .allocator = testing.allocator,
        .s = mlx.engine.stream(),
        .emb_cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 65536),
    };
    defer encoder.emb_cache.deinit();
    const model = EncodeTarget{ .config = &cfg, .handle = null, .vision_encoder = @ptrCast(@alignCast(&encoder)) };

    vision_block_test_hook = Probe.imgTower;
    vision_cache_test_allow = true;
    defer {
        vision_block_test_hook = null;
        vision_cache_test_allow = false;
    }

    const imgs = [_]chat_mod.ImageData{
        .{ .pixels = "\x2a", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    const blocks = [_]MediaBlock{.{ .kind = .image, .rows = 1 }};

    // Turn 1: predecoded supplies pixels without calling decode(), and result is cached under raw_key.
    const dec1 = try testing.allocator.alloc(?chat_mod.ImageData, 1);
    @memset(dec1, null);
    var media1 = DeferredMedia{ .allocator = testing.allocator, .images = &imgs, .videos = &.{}, .blocks = &blocks, .decoded = dec1 };
    defer media1.releaseDecoded();
    dec1[0] = .{ .pixels = try testing.allocator.dupe(u8, "\x2a"), .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
    var refusal: ?MediaRefusal = null;
    {
        var enc1 = try MediaEncode.begin(&sch, &model, &media1, 0, .{});
        defer enc1.end();
        while (enc1.step() == .more) {}
        const res1 = try enc1.finish(&refusal);
        defer _ = mlx.mlx_array_free(res1.embeddings.?);
        try testing.expectEqual(@as(usize, 0), Probe.decode_calls.load(.monotonic));
        try testing.expectEqual(@as(usize, 1), Probe.img_calls);
        try testing.expectEqual(@as(usize, 0), enc1.req.cached_images);
    }
    try testing.expectEqual(@as(usize, 0), media1.decoded.len);
    try testing.expectEqual(
        vision_emb_cache.imageDigest(16, 16, 2, 2, "\x2a"),
        encoder.emb_cache.decodedDigest(vision_emb_cache.keyEncoded(2, 2, "\x2a")) orelse return error.MissingDigest,
    );

    // Turn 2: same image with predecoded hits emb_cache (0 decodes, 0 tower calls) and still releases predecoded.
    const dec2 = try testing.allocator.alloc(?chat_mod.ImageData, 1);
    @memset(dec2, null);
    var media2 = DeferredMedia{ .allocator = testing.allocator, .images = &imgs, .videos = &.{}, .blocks = &blocks, .decoded = dec2 };
    defer media2.releaseDecoded();
    dec2[0] = .{ .pixels = try testing.allocator.dupe(u8, "\x2a"), .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
    {
        var enc2 = try MediaEncode.begin(&sch, &model, &media2, 0, .{});
        defer enc2.end();
        while (enc2.step() == .more) {}
        const res2 = try enc2.finish(&refusal);
        defer _ = mlx.mlx_array_free(res2.embeddings.?);
        try testing.expectEqual(@as(usize, 0), Probe.decode_calls.load(.monotonic));
        try testing.expectEqual(@as(usize, 1), Probe.img_calls);
        try testing.expectEqual(@as(usize, 1), enc2.req.cached_images);
    }
    try testing.expectEqual(@as(usize, 0), media2.decoded.len);
}

test "encode_media readRowsBytes/writeRowsBytes round-trips Cooler Media rows through VisionEmbCache" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;

    const media_a = try encode_media.makeMedia(4, 3, .float32);
    defer _ = mlx.mlx_array_free(media_a);
    const media_b = try encode_media.makeMedia(4, 3, .float32);
    defer _ = mlx.mlx_array_free(media_b);

    // Seed row 1..3 of media_a via writeRowsBytes, read back, store in VisionEmbCache, and restore into media_b.
    const src_vals = [_]f32{ 1.5, -2.25, 3.75, 4.0, 5.5, 6.25, -7.5, 8.0 };
    const dt_raw: u32 = @intCast(@backingInt(mlx.mlx_dtype.float32));
    try testing.expect(try encode_media.writeRowsBytes(media_a, 1, 2, 4, dt_raw, std.mem.sliceAsBytes(&src_vals)));

    // Oversized max_bytes cap skips readback cleanly without error.
    try testing.expect((try encode_media.readRowsBytes(testing.allocator, media_a, 1, 2, 8)) == null);

    const read_back = (try encode_media.readRowsBytes(testing.allocator, media_a, 1, 2, 4096)) orelse return error.TestUnexpectedNull;
    var cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 4096);
    defer cache.deinit();
    const k = vision_emb_cache.keyEncoded(4, 4, "test-image-bytes");
    cache.putOwned(k, 2, read_back.out_dim, read_back.dtype_raw, read_back.bytes);

    const hit = cache.get(k) orelse return error.TestUnexpectedNull;
    try testing.expect(try encode_media.writeRowsBytes(media_b, 0, 2, hit.out_dim, hit.dtype_raw, hit.bytes));
    // Mismatched dtype or out_dim cleanly returns false without corrupting media_b.
    try testing.expect(!try encode_media.writeRowsBytes(media_b, 0, 2, hit.out_dim + 1, hit.dtype_raw, hit.bytes));
    try testing.expect(!try encode_media.writeRowsBytes(media_b, 0, 2, hit.out_dim, @intCast(@backingInt(mlx.mlx_dtype.bfloat16)), hit.bytes));

    const verify = (try encode_media.readRowsBytes(testing.allocator, media_b, 0, 2, 4096)) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(verify.bytes);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&src_vals), verify.bytes);
}

test "EncodeRun caches image embeddings across rolling, duplicate, and video-interleaved turns" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;

    const Probe = struct {
        var img_calls: usize = 0;
        var decode_calls = std.atomic.Value(usize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decode_calls.fetchAdd(1, .monotonic);
            const px = allocator.dupe(u8, file) catch return null;
            return .{ .pixels = px, .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
        }
        fn imgTower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            img_calls += 1;
            const v: f32 = @floatFromInt(img.pixels[0]);
            const data = [_]f32{ v, v + 1, v + 2, v + 3 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.newData(&data, &[_]c_int{ 1, 1, 4 }, .float32);
        }
        fn vidTower(vid: VisionVideoPixels) anyerror!mlx.mlx_array {
            const first = std.mem.bytesAsSlice(f32, vid.pixels)[0];
            const data = [_]f32{ first, first + 10, first + 20, first + 30 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.newData(&data, &[_]c_int{ 1, 1, 4 }, .float32);
        }
    };
    Probe.img_calls = 0;
    Probe.decode_calls.store(0, .monotonic);

    const sch = EncodeContext{
        .allocator = testing.allocator,
        .io = testing.io,
        .vision = .{ .image_decode = media_state.VisionHooks.wrapImageDecode(Probe.decode) },
    };

    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_patch = 16, .qv_temporal_patch = 2 };
    var encoder = VisionEncoder{
        .allocator = testing.allocator,
        .s = mlx.engine.stream(),
        .emb_cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 65536),
    };
    defer encoder.emb_cache.deinit();

    const model = EncodeTarget{
        .config = &cfg,
        .handle = null,
        .vision_encoder = @ptrCast(@alignCast(&encoder)),
    };

    vision_block_test_hook = Probe.imgTower;
    video_group_test_hook = Probe.vidTower;
    vision_cache_test_allow = true;
    defer {
        vision_block_test_hook = null;
        video_group_test_hook = null;
        vision_cache_test_allow = false;
    }

    // Turn 1: two distinct undecoded images + one duplicate of image A.
    const imgs1 = [_]chat_mod.ImageData{
        .{ .pixels = "\x11", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x22", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x11", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    const blocks1 = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    var media1 = DeferredMedia{ .allocator = testing.allocator, .images = &imgs1, .videos = &.{}, .blocks = &blocks1 };
    var refusal: ?MediaRefusal = null;
    var enc1 = try MediaEncode.begin(&sch, &model, &media1, 0, .{});
    defer enc1.end();
    while (enc1.step() == .more) {}
    const res1 = try enc1.finish(&refusal);
    defer _ = mlx.mlx_array_free(res1.embeddings.?);
    try testing.expectEqual(@as(usize, 2), Probe.img_calls);
    try testing.expectEqual(@as(usize, 1), enc1.req.cached_images);

    // Turn 2: rolling window drops image A, keeps image B (cached), interleaves a video, adds image C (new).
    const decode_before_t2 = Probe.decode_calls.load(.monotonic);
    const frames = [_]f32{ 50, 51 };
    const imgs2 = [_]chat_mod.ImageData{
        .{ .pixels = "\x22", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x33", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    const vids2 = [_]chat_mod.VideoData{.{ .pixels = std.mem.sliceAsBytes(&frames), .grid_t = 1, .grid_h = 1, .grid_w = 2 }};
    const blocks2 = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .video, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    var media2 = DeferredMedia{ .allocator = testing.allocator, .images = &imgs2, .videos = &vids2, .blocks = &blocks2 };
    var enc2 = try MediaEncode.begin(&sch, &model, &media2, 0, .{});
    defer enc2.end();
    while (enc2.step() == .more) {}
    const res2 = try enc2.finish(&refusal);
    defer _ = mlx.mlx_array_free(res2.embeddings.?);
    try testing.expectEqual(@as(usize, 3), Probe.img_calls);
    try testing.expectEqual(decode_before_t2 + 1, Probe.decode_calls.load(.monotonic));
    try testing.expectEqual(@as(usize, 1), enc2.req.cached_images);
    try testing.expectEqual(@as(usize, 2), enc2.req.n_vision_tokens);
    try testing.expectEqual(@as(usize, 1), enc2.req.n_video_tokens);
    const out2 = (try encode_media.readRowsBytes(testing.allocator, res2.embeddings.?, 0, 3, 4096)) orelse return error.TestUnexpectedNull;
    defer testing.allocator.free(out2.bytes);
    const expected_vals2 = [_]f32{ 0x22, 0x23, 0x24, 0x25, 50, 60, 70, 80, 0x33, 0x34, 0x35, 0x36 };
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected_vals2), out2.bytes);

    // Turn 3: cancellation right after a cache hit releases all parts cleanly with no error latch.
    var cancel = std.atomic.Value(bool).init(false);
    var enc3 = try MediaEncode.begin(&sch, &model, &media2, 0, .{ .cancel = &cancel });
    defer enc3.end();
    try testing.expectEqual(EncodeRun.Step.more, enc3.step());
    cancel.store(true, .release);
    try testing.expectEqual(EncodeRun.Step.done, enc3.step());
    try @import("test_expect.zig").expectError(error.Cancelled, enc3.finish(&refusal));
    try testing.expect(!mlx.errorPending());
}

test "vision_queue: finishVisionRequest preserves OutOfMemory and Cancelled even when req.allocator fails" {
    comptime mt.verifyCompatibilityPredicates();
    const Failing = std.testing.FailingAllocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fa = Failing.init(testing.allocator, .{ .fail_index = 0 });
    const fail_alloc = fa.allocator();

    var cfg: ModelConfig = .{ .model_type = "qwen3_vl", .qv_heads = 16, .qv_patch = 16, .qv_merge = 2, .qv_temporal_patch = 2 };
    const imgs = [_]chat_mod.ImageData{.{ .pixels = "x", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 }};
    const blocks = [_]MediaBlock{.{ .kind = .image, .rows = 1 }};
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &imgs, .videos = &.{}, .blocks = &blocks };

    // Simulate a failed encode whose request allocator is exhausted when recording "OutOfMemory".
    var enc: MediaEncode = .{
        .ctx = .{ .allocator = fail_alloc, .io = io },
        .d = &media,
        .skip = .{},
        .images = &imgs,
        .videos = &.{},
        .rows = 1,
        .req = .{ .model = .{ .config = &cfg }, .images = &.{}, .allocator = fail_alloc },
    };
    enc.run = EncodeRun.begin(enc.ctx, &enc.req);
    enc.run.?.state = .over;
    defer enc.end();

    finishVisionRequest(enc.ctx, &enc.req, "OutOfMemory");
    var refusal: ?MediaRefusal = null;
    try @import("test_expect.zig").expectError(error.OutOfMemory, enc.finish(&refusal));

    finishVisionRequest(enc.ctx, &enc.req, encode_cancelled_error);
    try @import("test_expect.zig").expectError(error.Cancelled, enc.finish(&refusal));
}

test "EncodeRun dynamic vision: Step-2+ cache-eviction race, interleaved multi-slot single-attach, and cached 0-attach" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;

    const Probe = struct {
        var img_calls: usize = 0;
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            const px = allocator.dupe(u8, file) catch return null;
            return .{ .pixels = px, .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 };
        }
        fn imgTower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            img_calls += 1;
            const v: f32 = @floatFromInt(img.pixels[0]);
            const data = [_]f32{ v, v + 1, v + 2, v + 3 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.newData(&data, &[_]c_int{ 1, 1, 4 }, .float32);
        }
    };
    Probe.img_calls = 0;

    var hooks = vision_mod.DynamicTestHooks{};
    vision_mod.dynamic_test_hooks = &hooks;
    defer vision_mod.dynamic_test_hooks = null;
    vision_block_test_hook = Probe.imgTower;
    vision_cache_test_allow = true;
    defer {
        vision_block_test_hook = null;
        vision_cache_test_allow = false;
    }

    const sch = EncodeContext{
        .allocator = testing.allocator,
        .io = testing.io,
        .vision = .{ .image_decode = media_state.VisionHooks.wrapImageDecode(Probe.decode) },
    };

    var cfg = ModelConfig{ .num_hidden_layers = 0, .has_vision = true, .vision_dynamic = true, .vision_attach_bytes = 64 << 20, .qv_patch = 16, .qv_temporal_patch = 2 };
    var encoder = try VisionEncoder.initDynamic(testing.io, testing.allocator, "/virtual/dyn-model", cfg, cfg.vision_attach_bytes);
    defer encoder.deinit();
    // Tight cache holding at most 2 images (32 bytes = 2 * 16 bytes) so inserting a 3rd evicts LRU.
    encoder.emb_cache.deinit();
    encoder.emb_cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 32);

    const model = EncodeTarget{
        .config = &cfg,
        .handle = null,
        .vision_encoder = @ptrCast(@alignCast(&encoder)),
    };

    // Seed both image A and image B in cache before request starts (all_cached == true at step 1).
    const dt_raw: u32 = @intCast(@backingInt(mlx.mlx_dtype.float32));
    const vals_a = [_]f32{ 0x11, 0x12, 0x13, 0x14 };
    const vals_b = [_]f32{ 0x22, 0x23, 0x24, 0x25 };
    const key_a = vision_emb_cache.keyEncoded(2, 2, "\x11");
    const key_b = vision_emb_cache.keyEncoded(2, 2, "\x22");
    encoder.emb_cache.putCopy(key_a, 1, 4, dt_raw, std.mem.sliceAsBytes(&vals_a));
    encoder.emb_cache.putCopy(key_b, 1, 4, dt_raw, std.mem.sliceAsBytes(&vals_b));

    // Part A: Step-2+ cache-eviction race.
    // Step 1 hits cache for image A -> 0 attaches. Before step 2, evict image B -> step 2 misses,
    // lazily calls ensureTowerAttached(), encodes image B, and detaches on finish!
    const imgs_race = [_]chat_mod.ImageData{
        .{ .pixels = "\x11", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x22", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    const blocks2 = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    var media_race = DeferredMedia{ .allocator = testing.allocator, .images = &imgs_race, .videos = &.{}, .blocks = &blocks2 };
    var refusal: ?MediaRefusal = null;
    {
        var enc = try MediaEncode.begin(&sch, &model, &media_race, 0, .{});
        defer enc.end();

        // Step 1: image A hits cache -> 0 attaches, still detached.
        try testing.expectEqual(EncodeRun.Step.more, enc.step());
        try testing.expectEqual(@as(usize, 0), hooks.attach_calls);
        try testing.expect(!encoder.isAttached());

        // Evict image B before step 2 by inserting two other entries into the 32-byte cache.
        const evict_vals = [_]f32{ 1, 2, 3, 4 };
        encoder.emb_cache.putCopy(vision_emb_cache.keyEncoded(2, 2, "\xee"), 1, 4, dt_raw, std.mem.sliceAsBytes(&evict_vals));
        encoder.emb_cache.putCopy(vision_emb_cache.keyEncoded(2, 2, "\xff"), 1, 4, dt_raw, std.mem.sliceAsBytes(&evict_vals));
        try testing.expect(!encoder.emb_cache.contains(key_b));

        // Step 2: image B misses cache -> lazily attaches once, encodes, and detaches on .done!
        try testing.expectEqual(EncodeRun.Step.done, enc.step());
        try testing.expectEqual(@as(usize, 1), hooks.attach_calls);
        try testing.expectEqual(@as(usize, 1), hooks.detach_calls);
        try testing.expect(!encoder.isAttached());
        try testing.expectEqual(@as(usize, 1), Probe.img_calls);

        const res = try enc.finish(&refusal);
        defer _ = mlx.mlx_array_free(res.embeddings.?);
        const out = (try encode_media.readRowsBytes(testing.allocator, res.embeddings.?, 0, 2, 4096)) orelse return error.TestUnexpectedNull;
        defer testing.allocator.free(out.bytes);
        const want = [_]f32{ 0x11, 0x12, 0x13, 0x14, 0x22, 0x23, 0x24, 0x25 };
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), out.bytes);
    }

    // Part B: Interleaved multi-slot single-attach (two uncached requests share 1 attach).
    const imgs_c = [_]chat_mod.ImageData{
        .{ .pixels = "\x33", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x44", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    const imgs_d = [_]chat_mod.ImageData{
        .{ .pixels = "\x55", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x66", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    var media_c = DeferredMedia{ .allocator = testing.allocator, .images = &imgs_c, .videos = &.{}, .blocks = &blocks2 };
    var media_d = DeferredMedia{ .allocator = testing.allocator, .images = &imgs_d, .videos = &.{}, .blocks = &blocks2 };
    {
        var enc_c = try MediaEncode.begin(&sch, &model, &media_c, 0, .{});
        defer enc_c.end();
        var enc_d = try MediaEncode.begin(&sch, &model, &media_d, 0, .{});
        defer enc_d.end();

        // Slot C step 1 attaches once (off-ledger bill includes B_attach when detached).
        try testing.expectEqual(EncodeRun.Step.more, enc_c.step());
        try testing.expectEqual(@as(usize, 2), hooks.attach_calls);
        try testing.expect(encoder.isAttached());
        try testing.expectEqual(cfg.vision_attach_bytes, enc_c.run.?.effective_bill);

        // Slot D step 1 opens while already attached: reuses tower (0 extra attaches) and does NOT double-charge B_attach.
        try testing.expectEqual(EncodeRun.Step.more, enc_d.step());
        try testing.expectEqual(@as(usize, 2), hooks.attach_calls);
        try testing.expect(encoder.isAttached());
        try testing.expectEqual(@as(u64, 0), enc_d.run.?.effective_bill);

        // Slot C finishes: active_leases drops 2 -> 1, tower MUST stay attached for Slot D.
        try testing.expectEqual(EncodeRun.Step.done, enc_c.step());
        try testing.expectEqual(@as(usize, 1), hooks.detach_calls);
        try testing.expect(encoder.isAttached());

        // Slot D finishes: active_leases drops 1 -> 0, tower detaches cleanly.
        try testing.expectEqual(EncodeRun.Step.done, enc_d.step());
        try testing.expectEqual(@as(usize, 2), hooks.detach_calls);
        try testing.expect(!encoder.isAttached());

        const rc = try enc_c.finish(&refusal);
        defer _ = mlx.mlx_array_free(rc.embeddings.?);
        const rd = try enc_d.finish(&refusal);
        defer _ = mlx.mlx_array_free(rd.embeddings.?);
    }

    // Part C: All-cached repeat request (images 0x44 and 0x66 are the 2 MRU entries in the 32-byte cache) -> 0 attaches!
    const imgs_hit = [_]chat_mod.ImageData{
        .{ .pixels = "\x44", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
        .{ .pixels = "\x66", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2, .undecoded = true },
    };
    var media_hit = DeferredMedia{ .allocator = testing.allocator, .images = &imgs_hit, .videos = &.{}, .blocks = &blocks2 };
    {
        var enc_hit = try MediaEncode.begin(&sch, &model, &media_hit, 0, .{});
        defer enc_hit.end();
        while (enc_hit.step() == .more) {}
        const rhit = try enc_hit.finish(&refusal);
        defer _ = mlx.mlx_array_free(rhit.embeddings.?);
        try testing.expectEqual(@as(usize, 2), hooks.attach_calls);
        try testing.expectEqual(@as(usize, 2), hooks.detach_calls);
        try testing.expect(!encoder.isAttached());
        try testing.expectEqual(@as(usize, 2), enc_hit.req.cached_images);
    }
}

test "vision_queue: MediaEncode.begin is move-safe (no EncodeRun.req self-pointer) and TowerLease RAII releases idempotently" {
    // 1. Move-safety: construct MediaEncode in a helper stack frame, move it into another stack slot,
    // clobber the original slot, then step/finish/end without UB or leaks.
    const MoveHelper = struct {
        fn make(ctx: EncodeContext, target: EncodeTarget, d: *DeferredMedia) !MediaEncode {
            return MediaEncode.begin(ctx, target, d, 0, .{});
        }
    };
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    const ctx: EncodeContext = .{ .allocator = testing.allocator, .io = testing.io };
    const target: EncodeTarget = .{ .config = &cfg, .handle = null, .vision_encoder = null };
    const imgs = [_]chat_mod.ImageData{.{ .pixels = "\x01", .width = 16, .height = 16, .grid_h = 2, .grid_w = 2 }};
    const blocks = [_]MediaBlock{.{ .kind = .image, .rows = 1 }};
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &imgs, .videos = &.{}, .blocks = &blocks };

    var moved_from = try MoveHelper.make(ctx, target, &media);
    var moved_to = moved_from;
    // Poison the original stack slot to prove `moved_to` holds zero pointers into `moved_from`.
    @memset(std.mem.asBytes(&moved_from), 0xaa);
    defer moved_to.end();

    try testing.expectEqual(@as(u32, 1), moved_to.stepsLeft());
    try testing.expectEqual(EncodeRun.Step.done, moved_to.step());
    var refusal: ?MediaRefusal = null;
    try @import("test_expect.zig").expectError(error.MediaRefused, moved_to.finish(&refusal));
    try testing.expect(refusal != null);
    try testing.expect(std.mem.indexOf(u8, refusal.?.text(), "VisionEncoderNotLoaded") != null);

    // 2. VisionEncoder.Mode + TowerLease RAII: unloaded returns VisionEncoderNotLoaded;
    // dynamic acquires/releases refcounted leases idempotently and detaches cleanly at zero.
    var unloaded: VisionEncoder = .{ .allocator = testing.allocator, .s = .{ .ctx = null } };
    try testing.expect(!unloaded.isDynamic());
    try testing.expect(!unloaded.isAttached());
    try testing.expect(unloaded.activeTower() == null);
    try @import("test_expect.zig").expectError(error.VisionEncoderNotLoaded, unloaded.acquireTower());

    var hooks: vision_mod.DynamicTestHooks = .{};
    vision_mod.dynamic_test_hooks = &hooks;
    defer vision_mod.dynamic_test_hooks = null;

    const dyn_cfg = ModelConfig{ .has_vision = true, .vision_dynamic = true, .vision_attach_bytes = 64 << 20 };
    var dyn_enc = try VisionEncoder.initDynamic(testing.io, testing.allocator, "/virtual/lease-test", dyn_cfg, dyn_cfg.vision_attach_bytes);
    defer dyn_enc.deinit();

    var lease_a = try dyn_enc.acquireTower();
    defer lease_a.release();
    var lease_b = try dyn_enc.acquireTower();
    defer lease_b.release();
    try testing.expectEqual(@as(usize, 1), hooks.attach_calls);
    try testing.expectEqual(@as(usize, 0), hooks.detach_calls);
    try testing.expect(dyn_enc.isAttached());

    // Double-release on lease_a must be idempotent and MUST NOT drop lease_b's refcount.
    lease_a.release();
    lease_a.release();
    try testing.expectEqual(@as(usize, 0), hooks.detach_calls);
    try testing.expect(dyn_enc.isAttached());

    lease_b.release();
    try testing.expectEqual(@as(usize, 1), hooks.detach_calls);
    try testing.expect(!dyn_enc.isAttached());
}
