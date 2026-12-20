const std = @import("std");
const test_note = @import("test_note.zig");
const mlx = @import("mlx.zig");
const trunk = @import("trunk.zig");
const model_mod = @import("model.zig");
const vision_mod = @import("vision.zig");
const vision_emb_cache = @import("vision_emb_cache.zig");
const encode_media = @import("tensor/plan/encode_media.zig");
const chat_mod = @import("chat.zig");
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const io_util = @import("io_util.zig");
const arch_serve = @import("arch/handle.zig");
const ModelConfig = model_mod.ModelConfig;
const VisionEncoder = vision_mod.VisionEncoder;
const LoadedModel = model_registry_mod.LoadedModel;
const testing = std.testing;
const scheduler_mod = @import("scheduler.zig");
const expectError = @import("test_expect.zig").expectError;
const Scheduler = scheduler_mod.Scheduler;
const Slot = scheduler_mod.Slot;
const destroyAbandoned = scheduler_mod.destroyAbandoned;
const submitTestScheduler = scheduler_mod.submitTestScheduler;
const takeOrphanedVisionLocked = scheduler_mod.takeOrphanedVisionLocked;
const takeTeardownLocked = scheduler_mod.takeTeardownLocked;

pub var slot_vision_free_test_hook: ?*const fn (mlx.mlx_array) void = null;

/// The `VisionEncodeRequest.error_name` of an encode whose bill no longer fits when its turn comes.
pub const vision_headroom_error = "VisionHeadroomExceeded";

/// The `VisionEncodeRequest.error_name` of an image whose file would not decode.
pub const image_undecodable_error = "ImageUndecodable";

/// The `VisionEncodeRequest.error_name` of an encode its `EncodeSteps.cancel` stopped.
pub const encode_cancelled_error = "Cancelled";

/// One media block of the prompt, in prompt order: the soft-token rows it takes from the encoded array.
pub const MediaBlock = struct { kind: chat_mod.MediaPart.Kind, rows: usize };

/// A request's media, encoded on the inference thread once the prefix restore has fixed how much of it
/// the restored KV already holds. `images`/`videos` borrow buffers the handler keeps alive until
/// `Scheduler.complete` (an `undecoded` image's is its file, decoded only if the encode reaches it);
/// `deinit` frees only the lists.
pub const DeferredMedia = struct {
    allocator: std.mem.Allocator,
    images: []const chat_mod.ImageData,
    videos: []const chat_mod.VideoData,
    blocks: []const MediaBlock,
    /// Connection-thread time spent reading this request's images, for the `Multimodal:` line.
    decode_ns: u64 = 0,

    pub fn deinit(self: *DeferredMedia) void {
        const allocator = self.allocator;
        allocator.free(self.images);
        allocator.free(self.videos);
        allocator.free(self.blocks);
        allocator.destroy(self);
    }
};

/// A media encode the engine could not run: the connection thread's refusal of a request's media, the same text
/// and status.
pub const MediaRefusal = @import("scheduler/services.zig").MediaRefusal;

/// What a restored prefix lets the encode leave out.
pub const MediaSkip = struct { blocks: usize = 0, images: usize = 0, videos: usize = 0, rows: usize = 0 };

/// The leading blocks whose every soft-token row lies inside the restored prefix (`consumed_rows`
/// placeholders): their KV is restored, so their embeddings are never read. A block the restore point
/// cuts through is not skipped.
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

const EncodedMedia = struct { embeddings: ?mlx.mlx_array, skipped_rows: usize };

/// How an encode shares the inference thread: `cancel`, read before every step (one image, or one temporal-patch group
/// of a video), stops it and frees what it made.
pub const EncodeSteps = struct {
    cancel: ?*const std.atomic.Value(bool) = null,
};

/// The encode of what a restored prefix leaves uncovered, as a cursor the scheduler's loop steps between other
/// requests' ticks: `begin` (in place: the run points into it), `step` until `.done`, then `finish`; `end` after either.
pub const MediaEncode = struct {
    sch: *Scheduler,
    d: *const DeferredMedia,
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

    /// Encodes what `consumed_rows` of restored prefix leaves uncovered.
    pub fn begin(self: *MediaEncode, sch: *Scheduler, model: *LoadedModel, d: *const DeferredMedia, consumed_rows: usize, steps: EncodeSteps) !void {
        const skip = skippedMedia(d.blocks, consumed_rows);
        const blocks = d.blocks[skip.blocks..];
        var rows: usize = 0;
        for (blocks) |b| rows += b.rows;
        self.* = .{
            .sch = sch,
            .d = d,
            .skip = skip,
            .images = d.images[skip.images..],
            .videos = d.videos[skip.videos..],
            .rows = rows,
            .req = .{ .model = model, .images = &.{}, .allocator = sch.allocator, .steps = steps },
        };
        // The restore covers every block: nothing to encode.
        if (blocks.len == 0) return;
        errdefer self.end();
        const allocator = sch.allocator;
        self.pix = try allocator.alloc(VisionImagePixels, self.images.len);
        for (self.images, self.pix) |img, *p| p.* = .{ .pixels = img.pixels, .width = @intCast(img.width), .height = @intCast(img.height), .grid_h = img.grid_h, .grid_w = img.grid_w, .undecoded = img.undecoded };
        self.vids = try allocator.alloc(VisionVideoPixels, self.videos.len);
        for (self.videos, self.vids) |vid, *v| v.* = .{ .pixels = vid.pixels, .grid_t = vid.grid_t, .grid_h = vid.grid_h, .grid_w = vid.grid_w };
        self.order = try allocator.alloc(chat_mod.MediaPart.Kind, blocks.len);
        for (blocks, self.order) |b, *k| k.* = b.kind;
        const cfg = model.config.?;
        self.req.images = self.pix;
        self.req.videos = self.vids;
        self.req.order = self.order;
        self.req.bill_bytes = if (cfg.qv_heads == 0) 0 else if (sch.services.vision.encode_bill) |bill| bill(cfg, self.images, self.videos, rows) else 0;
        self.run = EncodeRun.begin(sch, &self.req);
    }

    /// Steps the encode has left: its images and its videos' frame groups.
    pub fn stepsLeft(self: *const MediaEncode) u32 {
        const run = self.run orelse return 0;
        if (run.state == .over) return 0;
        var n: usize = self.images.len - run.next_image;
        for (self.videos[run.next_video..]) |vid| n += vid.grid_t;
        return @intCast(@max(1, n -| run.group));
    }

    pub fn step(self: *MediaEncode) EncodeRun.Step {
        const run = if (self.run) |*r| r else return .done;
        const sw = io_util.Stopwatch.init(self.sch.io);
        defer self.encode_ns +|= sw.read();
        return run.step();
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
        if (req.error_name) |name| {
            if (std.mem.eql(u8, name, encode_cancelled_error)) return error.Cancelled;
            if (std.mem.eql(u8, name, image_undecodable_error)) {
                refusal.* = MediaRefusal.init(false, "image {d} could not be decoded: the payload is not a readable JPEG, PNG, GIF, BMP or WebP image", .{self.skip.images + req.failed_image + 1});
                return error.MediaRefused;
            }
            // A refusal for memory is the request's own 503, as a prefill's is.
            if (std.mem.eql(u8, name, "TransientCapExceeded")) return error.TransientCapExceeded;
            if (std.mem.eql(u8, name, "OutOfMemory")) return error.OutOfMemory;
            const fit = if (std.mem.eql(u8, name, vision_headroom_error)) (if (self.run.?.sch.services.vision.fit_fault) |f| f(cfg, self.images, self.videos, self.rows, req.available_bytes) else null) else null;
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
        const allocator = self.sch.allocator;
        const turn = @import("arch/handle.zig").turnFor(self.req.model.handle, self.req.model.config);
        defer turn.end();
        if (self.run) |*r| {
            if (!self.logged) self.logFailed();
            r.end();
        }
        self.run = null;
        if (self.req.result) |arr| freeVisionArray(arr);
        self.req.result = null;
        if (self.req.error_name) |name| allocator.free(name);
        self.req.error_name = null;
        allocator.free(self.pix);
        allocator.free(self.vids);
        allocator.free(self.order);
        self.pix = &.{};
        self.vids = &.{};
        self.order = &.{};
    }
};

/// `MediaEncode` in one piece.
pub fn encodeMediaAfterRestore(sch: *Scheduler, model: *LoadedModel, d: *const DeferredMedia, consumed_rows: usize, steps: EncodeSteps, refusal: *?MediaRefusal) !EncodedMedia {
    var encode: MediaEncode = undefined;
    try encode.begin(sch, model, d, consumed_rows, steps);
    defer encode.end();
    while (encode.step() == .more) {}
    return encode.finish(refusal);
}

/// Tests only: stands in for the tower on one image block.
var vision_block_test_hook: ?*const fn (VisionImagePixels) anyerror!mlx.mlx_array = null;
/// Tests only: stands in for the tower on one temporal-patch group of a video (`grid_t` 1).
var video_group_test_hook: ?*const fn (VisionVideoPixels) anyerror!mlx.mlx_array = null;
/// Tests only: enables `VisionEncoder.emb_cache` alongside tower hooks for integrated `EncodeRun` cache tests.
var vision_cache_test_allow: bool = false;

pub const orphan_vision_cap = 16;

/// Inference thread only (the sole mlx caller), like every other free of a slot's arrays.
pub fn freeVisionArray(ve: mlx.mlx_array) void {
    if (@import("builtin").is_test and slot_vision_free_test_hook != null) {
        slot_vision_free_test_hook.?(ve);
    } else {
        _ = mlx.mlx_array_free(ve);
    }
}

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
    /// Plan 05 Phase D: target model whose `vision_encoder` services this
    /// request. The conn thread holds a refcount (via `ensureLoaded`) for
    /// the duration of the call.
    model: *model_registry_mod.LoadedModel,
    /// Per-image float32 CHW pixel buffers. Borrowed; must outlive the call.
    images: []const VisionImagePixels,
    /// Per-video pre-patchified pixel buffers. Borrowed; must outlive the call.
    /// Qwen-only (video_token_id != 0) — empty on every other arch.
    videos: []const VisionVideoPixels = &.{},
    /// Audio: per-clip raw float32-LE 16 kHz mono sample
    /// buffers. Borrowed; must outlive the call. The inference thread frames
    /// each into 640-sample tokens and projects them through the audio embedder.
    audio: []const []const u8 = &.{},
    /// The prompt order of the image and video blocks (each kind in its own
    /// list order); empty means every image, then every video.
    order: []const chat_mod.MediaPart.Kind = &.{},
    /// Output: encoded embedding tensor on success — image and video soft
    /// tokens in `order`, then audio soft tokens, concatenated along the token
    /// axis so the splice scatters each row into its placeholder.
    /// Ownership transfers to the caller.
    result: ?mlx.mlx_array = null,
    /// Output: number of vision / video / audio soft tokens in `result` (in
    /// that order). The caller inserts exactly this many image / video / audio
    /// placeholders.
    n_vision_tokens: usize = 0,
    n_video_tokens: usize = 0,
    /// `request_media.visionEncodeBill` of this request; the inference thread refuses the encode when
    /// the GPU has less left when its turn comes. 0 = unbilled.
    bill_bytes: u64 = 0,
    /// Output: what the GPU had left when `vision_headroom_error` refused the encode.
    available_bytes: u64 = 0,
    /// Output: error name on failure. Owned by `allocator`; caller frees.
    error_name: ?[]const u8 = null,
    /// Output: which image (an index into `images`) `image_undecodable_error` names.
    failed_image: usize = 0,
    /// Output: number of images fulfilled from the per-model host-RAM vision embedding cache.
    cached_images: usize = 0,
    /// Output: time spent decoding `undecoded` images.
    decode_ns: u64 = 0,
    steps: EncodeSteps = .{},
    /// Done flag (under done_mu). Caller's wait-loop drains the cond when
    /// this flips true.
    done: bool = false,
    allocator: std.mem.Allocator,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,
};

/// Most image decodes that run at once, and so most decoded images the host holds for one request.
pub const decode_workers = 8;

/// Soft ceiling on decoded patch bytes held simultaneously inside one `ImageDecodeWindow`.
/// Small images fill all `decode_workers` slots; max-grid images narrow the window so a single
/// request (or several concurrent requests before admission) cannot pin hundreds of MiB per window.
pub const decode_window_max_bytes: u64 = 128 * 1024 * 1024;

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

/// An `undecoded` image's file to its pixels; null cannot decode.
pub const ImageDecodeFn = *const fn (std.mem.Allocator, []const u8, *const model_mod.ModelConfig) ?chat_mod.ImageData;

/// Decodes the `undecoded` images of a request `decode_workers` at a time, one thread each, and frees
/// each decoded image once its reader (the media key, the tower call) is done with it: a request of
/// many screenshots never holds more than a window of decoded patches.
pub const ImageDecodeWindow = struct {
    allocator: std.mem.Allocator,
    config: ?*const model_mod.ModelConfig,
    decode: ?ImageDecodeFn,
    images: []const VisionImagePixels,
    emb_cache: ?*const vision_emb_cache.VisionEmbCache = null,
    first: usize = 0,
    len: usize = 0,
    slots: [decode_workers]?chat_mod.ImageData = @splat(null),
    skipped: [decode_workers]bool = @splat(false),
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
                    if (w.emb_cache) |c| if (src.grid_h > 0 and src.grid_w > 0 and c.contains(vision_emb_cache.keyEncoded(src.grid_h, src.grid_w, src.pixels))) {
                        w.skipped[i] = true;
                        continue;
                    };
                    w.slots[i] = decode(w.allocator, src.pixels, config);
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
            const need = estimatedDecodedPatchBytes(self.images[from + window_len], self.config);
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
        if (index < self.first or index >= self.first + self.len) self.refill(index);
        const slot_idx = index - self.first;
        if (self.slots[slot_idx] == null and self.skipped[slot_idx]) {
            self.skipped[slot_idx] = false;
            const started = nowNs();
            if (self.decode) |decode| if (self.config) |config| {
                self.slots[slot_idx] = decode(self.allocator, src.pixels, config);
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
        if (index < self.first or index >= self.first + self.len) return;
        const slot = &self.slots[index - self.first];
        if (slot.*) |img| self.allocator.free(img.pixels);
        slot.* = null;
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
    if (@import("builtin").is_test) if (vision_block_test_hook) |hook| return hook(img);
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
    if (@import("builtin").is_test) if (video_group_test_hook) |hook| return hook(group);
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

/// One vision encode as a cursor on the inference thread: each `step` encodes one image or one temporal-patch group of
/// a video inside the encode's bill phase, and the step that says `.done` has set `req.result` or `req.error_name`.
/// Between two steps the thread is the caller's (other requests' ticks run under their own caps). `end` frees what a
/// run that stops early still holds. Routes through `req.model.vision_encoder`: each LoadedModel has its own.
pub const EncodeRun = struct {
    sch: *Scheduler,
    req: *VisionEncodeRequest,
    /// Soft tokens so far: images and videos in prompt `order`, so the single splice channel scatters them in the
    /// order of the placeholder rows.
    emb_parts: std.ArrayList(mlx.mlx_array) = .empty,
    window: ImageDecodeWindow,
    /// A tower that writes the request's rows into the request's own buffer takes it sized from every image's grid,
    /// and writes each image into it in turn: no image's rows are joined after.
    media: ?mlx.mlx_array = null,
    media_row: usize = 0,
    n_vision: usize = 0,
    n_video: usize = 0,
    cached_images: usize = 0,
    next_image: usize = 0,
    next_video: usize = 0,
    /// The video frame group the next step encodes, inside the block at the cursor.
    group: u32 = 0,
    state: enum { opening, stepping, over } = .opening,

    pub const Step = enum { more, done };

    pub fn begin(sch: *Scheduler, req: *VisionEncodeRequest) EncodeRun {
        const hooked = @import("builtin").is_test and (vision_block_test_hook != null or video_group_test_hook != null);
        const allow_cache = !hooked or (@import("builtin").is_test and vision_cache_test_allow);
        const emb_cache: ?*const vision_emb_cache.VisionEmbCache = if (allow_cache)
            if (req.model.vision_encoder) |ve| &ve.emb_cache else null
        else
            null;
        return .{ .sch = sch, .req = req, .window = .{ .allocator = req.allocator, .config = req.model.config, .decode = sch.services.vision.image_decode, .images = req.images, .emb_cache = emb_cache } };
    }

    pub fn end(self: *EncodeRun) void {
        const turn = @import("arch/handle.zig").turnFor(self.req.model.handle, self.req.model.config);
        defer turn.end();
        for (self.emb_parts.items) |e| freeVisionArray(e);
        self.emb_parts.deinit(self.req.allocator);
        self.emb_parts = .empty;
        if (self.media) |md| freeVisionArray(md);
        self.media = null;
        self.window.deinit();
        self.state = .over;
    }

    fn fail(self: *EncodeRun, name: []const u8) Step {
        for (self.emb_parts.items) |e| freeVisionArray(e);
        self.emb_parts.clearRetainingCapacity();
        if (self.media) |md| freeVisionArray(md);
        self.media = null;
        self.window.deinit();
        finishVisionRequest(self.sch, self.req, name);
        self.state = .over;
        return .done;
    }

    pub fn step(self: *EncodeRun) Step {
        const req = self.req;
        if (self.state == .over) return .done;
        const turn = @import("arch/handle.zig").turnFor(req.model.handle, req.model.config);
        defer turn.end();
        if (req.steps.cancel) |c| if (c.load(.acquire)) return self.fail(encode_cancelled_error);
        const vision_enc = req.model.vision_encoder orelse return self.fail("VisionEncoderNotLoaded");
        // A test's hook stands in for the encoder, whose handle it never reads.
        const hooked = @import("builtin").is_test and (vision_block_test_hook != null or video_group_test_hook != null);
        if (self.state == .opening) {
            if (req.images.len == 0 and req.videos.len == 0 and req.audio.len == 0) return self.fail("EmptyImages");
            // The connection thread's fit check ran before the queue: a prefill's cache growth, or the
            // output of an encode ahead of this one, may have taken the headroom since. A load on the ledger reserved the encode
            // with its request (`static_bill.admit`), so no live reading gates it.
            if (req.bill_bytes > 0) if (self.sch.services.vision.encode_available) |available_fn| if (req.model.config) |cfg| if (cfg.static_ledger == null) {
                const available = available_fn(cfg);
                if (req.bill_bytes > available) {
                    req.available_bytes = available;
                    return self.fail(vision_headroom_error);
                }
            };
            if (req.order.len > 0 and req.order.len != req.images.len + req.videos.len) return self.fail("MediaOrderMismatch");
        }
        if (req.model.config) |cfg| arch_serve.enterVision(req.bill_bytes, cfg);
        defer if (req.model.config) |cfg| arch_serve.leaveVision(cfg);
        if (self.state == .opening) {
            self.state = .stepping;
            if (!hooked and vision_enc.writesMedia()) {
                const cfg = req.model.config orelse return self.fail("VisionEncoderNotLoaded");
                if (req.model.handle == null) return self.fail("VisionEncoderNotLoaded");
                if (req.audio.len > 0 or (req.videos.len > 0 and !vision_enc.supportsVideo())) return self.fail("NoVideoEncoder");
                const merge = @import("arch/media.zig").preproc(cfg).merge;
                var rows: usize = 0;
                for (req.images) |img| rows += @import("arch/media.zig").imageRows(cfg, merge, img.grid_h, img.grid_w);
                for (req.videos) |vid| rows += @as(usize, vid.grid_t) * @import("arch/media.zig").imageRows(cfg, merge, vid.grid_h, vid.grid_w);
                self.media = vision_enc.tower.?.makeMedia(rows) catch |err| return self.fail(mlx.settledErrorName(err));
            }
        }
        const block = self.next_image + self.next_video;
        if (block < req.images.len + req.videos.len) {
            const is_image = if (req.order.len > 0) req.order[block] == .image else block < req.images.len;
            if ((is_image and self.next_image == req.images.len) or (!is_image and self.next_video == req.videos.len)) return self.fail("MediaOrderMismatch");
            // A step is an image, or one temporal-patch group of a video.
            const n_groups: u32 = if (is_image) 1 else req.videos[self.next_video].grid_t;
            if (self.group < n_groups) {
                if (self.encodeStep(vision_enc, is_image)) |name| return self.fail(name);
                self.group += 1;
            }
            if (self.group >= n_groups) {
                self.group = 0;
                if (is_image) self.next_image += 1 else self.next_video += 1;
            }
            if (self.next_image + self.next_video < req.images.len + req.videos.len) return .more;
        }
        self.state = .over;
        if (self.media) |md| {
            self.media = null;
            self.finishWith(md);
            return .done;
        }
        if (self.emb_parts.items.len == 0) return self.fail("EmptyImages");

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
                const settled = mlx.settledErrorName(error.MlxError);
                return self.fail(if (std.mem.eql(u8, settled, "MlxError")) "ConcatenateFailed" else settled);
            }
            for (self.emb_parts.items) |e| freeVisionArray(e);
            self.emb_parts.clearRetainingCapacity();
        }
        self.finishWith(combined);
        return .done;
    }

    fn cacheMlxArray(cache: *vision_emb_cache.VisionEmbCache, key: vision_emb_cache.Key, emb: mlx.mlx_array, rows: usize) !void {
        if (cache.max_bytes == 0 or rows == 0) return;
        const rows_u32 = std.math.cast(u32, rows) orelse return;
        if (mlx.engine.isOurs(emb)) {
            if (try encode_media.readRowsBytes(cache.allocator, emb, 0, rows, cache.max_bytes)) |r| {
                cache.putOwned(key, rows_u32, r.out_dim, r.dtype_raw, r.bytes);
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
        if (len == 0 or len > cache.max_bytes) return;
        if (mlx.mlx_array_eval(emb) != 0) return error.MlxError;
        const st = mlx.mlx_array_strides(emb);
        if (st[2] != 1 or (rows > 1 and st[1] != out_dim)) return;
        const ptr: ?[*]const u8 = switch (dt) {
            .float32 => if (mlx.mlx_array_data_float32(emb)) |p| @ptrCast(p) else null,
            .bfloat16 => if (mlx.mlx_array_data_bfloat16(emb)) |p| @ptrCast(p) else null,
            .float16 => if (mlx.mlx_array_data_float16(emb)) |p| @ptrCast(p) else null,
            else => null,
        };
        if (ptr) |p| cache.putCopy(key, rows_u32, out_dim_u32, @intCast(@backingInt(dt)), p[0..len]);
    }

    fn applyCachedImage(self: *EncodeRun, vision_enc: *VisionEncoder, hit: vision_emb_cache.CachedImage, expected_rows: ?usize) !bool {
        if (self.media) |*md| {
            const rows = expected_rows orelse return false;
            if (hit.rows != rows) return false;
            if (!try encode_media.writeRowsBytes(md.*, self.media_row, rows, hit.out_dim, hit.dtype_raw, hit.bytes)) return false;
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
        self.emb_parts.append(self.req.allocator, emb) catch |err| {
            freeVisionArray(emb);
            return err;
        };
        self.n_vision += hit.rows;
        self.cached_images += 1;
        return true;
    }

    /// Encodes the image or frame group at the cursor; the failure's name, or null.
    fn encodeStep(self: *EncodeRun, vision_enc: *VisionEncoder, is_image: bool) ?[]const u8 {
        const req = self.req;
        const media_mod = @import("arch/media.zig");
        const hooked = @import("builtin").is_test and (vision_block_test_hook != null or video_group_test_hook != null);
        const allow_cache = !hooked or (@import("builtin").is_test and vision_cache_test_allow);
        var image_cache_key: ?vision_emb_cache.Key = null;
        const emb = (if (is_image) blk: {
            const im = req.images[self.next_image];
            const raw_key: ?vision_emb_cache.Key = if (allow_cache and vision_enc.emb_cache.max_bytes > 0 and im.undecoded and im.grid_h > 0 and im.grid_w > 0)
                vision_emb_cache.keyEncoded(im.grid_h, im.grid_w, im.pixels)
            else
                null;
            if (raw_key) |rk| {
                const expected_rows: ?usize = if (self.media != null)
                    media_mod.imageRows(req.model.config.?, media_mod.preproc(req.model.config.?).merge, im.grid_h, im.grid_w)
                else
                    null;
                if (vision_enc.emb_cache.get(rk)) |hit| {
                    const applied = self.applyCachedImage(vision_enc, hit, expected_rows) catch |err| return mlx.settledErrorName(err);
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
            if (allow_cache and vision_enc.emb_cache.max_bytes > 0) {
                const use_raw = raw_key != null and px.grid_h == im.grid_h and px.grid_w == im.grid_w;
                const key = if (use_raw) raw_key.? else vision_emb_cache.keyDecoded(px.grid_h, px.grid_w, px.pixels);
                image_cache_key = key;
                if (!use_raw) {
                    const expected_rows: ?usize = if (self.media != null)
                        media_mod.imageRows(req.model.config.?, media_mod.preproc(req.model.config.?).merge, px.grid_h, px.grid_w)
                    else
                        null;
                    if (vision_enc.emb_cache.get(key)) |hit| {
                        const applied = self.applyCachedImage(vision_enc, hit, expected_rows) catch |err| return mlx.settledErrorName(err);
                        if (applied) return null;
                    }
                }
            }
            if (self.media) |*md| {
                const rows = media_mod.imageRows(req.model.config.?, media_mod.preproc(req.model.config.?).merge, px.grid_h, px.grid_w);
                vision_enc.tower.?.encodeInto(@import("arch/handle.zig").trunk(req.model.handle.?), md, self.media_row, px.pixels, px.grid_h, px.grid_w) catch |err| return mlx.settledErrorName(err);
                if (image_cache_key) |key| {
                    if (std.math.cast(u32, rows)) |rows_u32| {
                        if (encode_media.readRowsBytes(vision_enc.emb_cache.allocator, md.*, self.media_row, rows, vision_enc.emb_cache.max_bytes) catch |err| return mlx.settledErrorName(err)) |r| {
                            vision_enc.emb_cache.putOwned(key, rows_u32, r.out_dim, r.dtype_raw, r.bytes);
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
            if (self.media) |*md| {
                const bytes = vid.pixels.len / vid.grid_t;
                const group_pixels = vid.pixels[self.group * bytes ..][0..bytes];
                const rows = media_mod.imageRows(req.model.config.?, media_mod.preproc(req.model.config.?).merge, vid.grid_h, vid.grid_w);
                vision_enc.tower.?.encodeInto(@import("arch/handle.zig").trunk(req.model.handle.?), md, self.media_row, group_pixels, vid.grid_h, vid.grid_w) catch |err| return mlx.settledErrorName(err);
                self.media_row += rows;
                self.n_video += rows;
                return null;
            }
            break :blk encodeVideoGroup(vision_enc, vid, self.group);
        }) catch |err| return mlx.settledErrorName(err);
        const rows: usize = @intCast(mlx.getShape(emb)[1]);
        if (is_image) {
            if (image_cache_key) |key| {
                cacheMlxArray(&vision_enc.emb_cache, key, emb, rows) catch |err| {
                    freeVisionArray(emb);
                    return mlx.settledErrorName(err);
                };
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

    fn finishWith(self: *EncodeRun, result: mlx.mlx_array) void {
        const req = self.req;
        req.done_mu.lockUncancelable(self.sch.io);
        defer req.done_mu.unlock(self.sch.io);
        req.result = result;
        req.n_vision_tokens = self.n_vision;
        req.n_video_tokens = self.n_video;
        req.cached_images = self.cached_images;
        req.done = true;
        req.done_cond.broadcast(self.sch.io);
    }
};

/// Encode one or more images on the inference thread into `req.result`, in one piece. On error, sets `req.error_name`.
pub fn runVisionEncode(sch: *Scheduler, req: *VisionEncodeRequest) void {
    var run = EncodeRun.begin(sch, req);
    defer run.end();
    while (run.step() == .more) {}
}

fn finishVisionRequest(sch: *Scheduler, req: *VisionEncodeRequest, err_name: []const u8) void {
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    if (req.error_name) |old| req.allocator.free(old);
    req.error_name = req.allocator.dupe(u8, err_name) catch null;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

test "a cleanup allocation failure never frees MLX on the connection thread" {
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn complete(sch: *Scheduler, slots: []const *Slot) void {
            for (slots) |slot| sch.complete(slot);
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    Probe.frees = 0;
    Probe.off_thread_frees = 0;
    slot_vision_free_test_hook = Probe.free;
    defer slot_vision_free_test_hook = null;
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    const allocator = failing.allocator();
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    for (0..12) |_| {
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        var slots: [2]*Slot = undefined;
        for (&slots) |*slot| slot.* = try sch.submit(.{
            .model = &model,
            .prompt_ids = &.{1},
            .sampling = .{},
            .eos_token_ids = &.{},
            .max_tokens = 1,
            .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
        });
        failing.fail_index = failing.alloc_index;
        failing.resize_fail_index = failing.resize_index;
        const conn = try std.Thread.spawn(.{}, Probe.complete, .{ &sch, &slots });
        conn.join();
        try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
        try testing.expectEqual(@as(usize, 0), Probe.frees);
        try testing.expectEqual(@as(usize, 0), sch.in_flight);
    }
    var queued_count: usize = 0;
    var cur = sch.cleanup_head;
    while (cur) |s| : (cur = s.cleanup_next) queued_count += 1;
    try testing.expectEqual(@as(usize, 24), queued_count);
    sch.deinitCleanupQueueForTest();
    try testing.expectEqual(@as(usize, 24), Probe.frees);
    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
}

test "an image request keeps its drafter: verify carries the M-RoPE positions, the drafter reads the sequence" {
    const Probe = struct {
        fn free(_: mlx.mlx_array) void {}
    };
    slot_vision_free_test_hook = Probe.free;
    defer slot_vision_free_test_hook = null;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{1},
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .enable_drafter = true,
        .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
    });
    try testing.expect(slot.enable_drafter);
    sch.complete(slot);
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "a submit that fails once its slot is built hands the slot to the inference thread" {
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn submit(sch: *Scheduler, model: *LoadedModel, slot: *?*Slot, err: *?anyerror) void {
            slot.* = sch.submit(.{
                .model = model,
                .prompt_ids = &.{1},
                .sampling = .{},
                .eos_token_ids = &.{},
                .max_tokens = 1,
                .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
            }) catch |e| {
                err.* = e;
                return;
            };
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    slot_vision_free_test_hook = Probe.free;
    defer slot_vision_free_test_hook = null;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var handed_over: usize = 0;
    var fail_at: usize = 0;
    while (fail_at < 32) : (fail_at += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_at });
        const allocator = failing.allocator();
        var sch = submitTestScheduler(allocator, 2);
        defer sch.pending.deinit(allocator);
        defer sch.prefilling.deinit(allocator);
        Probe.frees = 0;
        Probe.off_thread_frees = 0;
        var slot: ?*Slot = null;
        var err: ?anyerror = null;
        const conn = try std.Thread.spawn(.{}, Probe.submit, .{ &sch, &model, &slot, &err });
        conn.join();
        try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
        if (slot) |s| sch.complete(s);
        // The inference thread's pass over what the connection left behind.
        var batch: [16]*Slot = undefined;
        const take = takeTeardownLocked(&sch, &batch);
        for (batch[0..take.cleanup_n]) |s| s.deinit();
        const built = slot != null or take.abandoned != null;
        if (take.abandoned != null) handed_over += 1;
        destroyAbandoned(take.abandoned);
        try testing.expectEqual(@as(usize, if (built) 1 else 0), Probe.frees);
        try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
    }
    // prefilling and pending each grow once after the slot is built.
    try testing.expect(handed_over >= 2);

    var shut = submitTestScheduler(testing.allocator, 2);
    shut.shutdown.store(true, .release);
    Probe.frees = 0;
    var shut_slot: ?*Slot = null;
    var shut_err: ?anyerror = null;
    const shut_conn = try std.Thread.spawn(.{}, Probe.submit, .{ &shut, &model, &shut_slot, &shut_err });
    shut_conn.join();
    try testing.expect(shut_err.? == error.Shutdown);
    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
    destroyAbandoned(shut.abandoned);
    try testing.expectEqual(@as(usize, 1), Probe.frees);
}

test "a submit that fails before its slot exists hands the vision array to the inference thread" {
    try test_note.needArchs(&.{"glm5"});
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn submit(sch: *Scheduler, model: *LoadedModel, err: *?anyerror) void {
            _ = sch.submit(.{
                .model = model,
                .prompt_ids = &.{1},
                .sampling = .{},
                .eos_token_ids = &.{},
                .max_tokens = 1,
                .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
            }) catch |e| {
                err.* = e;
            };
        }
        /// One connection-thread submit that must fail, then the inference thread's drain.
        fn expectHandedOver(allocator: std.mem.Allocator, model: *LoadedModel, kv: trunk.KVQuantConfig, want: ?anyerror) !void {
            var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
            sch.allocator = allocator;
            sch.io = testing.io;
            sch.kv_quant = kv;
            sch.queue_mu = .init;
            sch.queue_cond = .init;
            sch.submit_cond = .init;
            sch.shutdown = .init(false);
            sch.queue_cap = 2;
            sch.in_flight = 0;
            sch.req_seq = .init(scheduler_mod.first_request_id);
            sch.pending = .empty;
            sch.cleanup_head = null;
            sch.cleanup_tail = null;
            sch.prefilling = .empty;
            sch.orphan_vision_n = 0;
            defer sch.pending.deinit(allocator);
            defer sch.prefilling.deinit(allocator);
            frees = 0;
            off_thread_frees = 0;
            var err: ?anyerror = null;
            const conn = try std.Thread.spawn(.{}, submit, .{ &sch, model, &err });
            conn.join();
            if (want) |w| try testing.expectEqual(w, err.?) else try testing.expect(err != null);
            try testing.expectEqual(@as(usize, 0), off_thread_frees);
            try testing.expectEqual(@as(usize, 0), frees);
            var buf: [orphan_vision_cap]mlx.mlx_array = undefined;
            const n = takeOrphanedVisionLocked(&sch, &buf);
            for (buf[0..n]) |ve| freeVisionArray(ve);
            try testing.expectEqual(@as(usize, 1), n);
            try testing.expectEqual(@as(usize, 1), frees);
            try testing.expectEqual(@as(usize, 0), off_thread_frees);
            try testing.expectEqual(@as(usize, 0), takeOrphanedVisionLocked(&sch, &buf));
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    slot_vision_free_test_hook = Probe.free;
    defer slot_vision_free_test_hook = null;

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.handle = null;

    model.config = null;
    try Probe.expectHandedOver(testing.allocator, &model, .dense, error.ModelNotReady);

    var glm_cfg = ModelConfig{ .num_hidden_layers = 0, .model_type = "glm5_next" };
    model.config = &glm_cfg;
    try Probe.expectHandedOver(testing.allocator, &model, .affine(4), error.GlmKvQuantUnsupported);

    // Every allocation Slot.init makes is a point where it can fail.
    model.config = &cfg;
    var counting = testing.FailingAllocator.init(testing.allocator, .{});
    const probe_slot = try Slot.init(counting.allocator(), testing.io, &cfg, .{
        .prompt_ids = &.{1},
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .vision_embeddings = null,
        .model = &model,
    }, .dense);
    probe_slot.deinit();
    try testing.expect(counting.alloc_index > 0);
    for (0..counting.alloc_index) |fail_index| {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        try Probe.expectHandedOver(failing.allocator(), &model, .dense, error.OutOfMemory);
    }
}

test "a queued vision encode is refused when its bill no longer fits, and an earlier output counts as spent" {
    const Probe = struct {
        var capacity: u64 = 0;
        var resident: u64 = 0;
        var tower_runs: usize = 0;
        fn available(_: *const ModelConfig) u64 {
            return capacity -| resident;
        }
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            tower_runs += 1;
            resident += 100;
            const rows = [_]f32{ 0, 0, 0, 0 };
            return mlx.mlx_array_new_data(&rows, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
        fn run(sch: *Scheduler, model: *LoadedModel, bill: u64) !VisionEncodeRequest {
            const pixels = [_]VisionImagePixels{.{ .pixels = &.{}, .width = 1, .height = 1 }};
            var req = VisionEncodeRequest{ .model = model, .images = &pixels, .bill_bytes = bill, .allocator = testing.allocator };
            runVisionEncode(sch, &req);
            return req;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = Probe.available;
    defer vision_block_test_hook = null;

    // Headroom shrank after the connection thread's check: the tower never runs.
    Probe.capacity = 50;
    Probe.resident = 0;
    Probe.tower_runs = 0;
    const refused = try Probe.run(&sch, &model, 100);
    defer if (refused.error_name) |e| testing.allocator.free(e);
    try testing.expectEqualStrings(vision_headroom_error, refused.error_name orelse return error.TestExpectedRefusal);
    try testing.expectEqual(@as(u64, 50), refused.available_bytes);
    try testing.expect(refused.done);
    try testing.expect(refused.result == null);
    try testing.expectEqual(@as(usize, 0), Probe.tower_runs);

    // Two encodes queued together: the first fits, and its output (held by its connection thread)
    // leaves the second without room.
    Probe.capacity = 150;
    Probe.resident = 0;
    const first = try Probe.run(&sch, &model, 100);
    defer if (first.result) |r| {
        _ = mlx.mlx_array_free(r);
    };
    try testing.expect(first.error_name == null);
    try testing.expectEqual(@as(usize, 1), Probe.tower_runs);
    const second = try Probe.run(&sch, &model, 100);
    defer if (second.error_name) |e| testing.allocator.free(e);
    try testing.expectEqualStrings(vision_headroom_error, second.error_name orelse return error.TestExpectedRefusal);
    try testing.expectEqual(@as(u64, 50), second.available_bytes);
    try testing.expectEqual(@as(usize, 1), Probe.tower_runs);

    // An unbilled request (a tower with no bill) is never refused here.
    const unbilled = try Probe.run(&sch, &model, 0);
    defer if (unbilled.result) |r| {
        _ = mlx.mlx_array_free(r);
    };
    try testing.expect(unbilled.error_name == null);

    // A load on the ledger: the request's admission reserved its encode, so no live reading gates it.
    var lines: @import("billing/ledger.zig").Ledger = .{};
    cfg.static_ledger = &lines;
    defer cfg.static_ledger = null;
    Probe.capacity = 0;
    const runs = Probe.tower_runs;
    const on_ledger = try Probe.run(&sch, &model, 100);
    defer if (on_ledger.result) |r| {
        _ = mlx.mlx_array_free(r);
    };
    defer if (on_ledger.error_name) |e| testing.allocator.free(e);
    try testing.expect(on_ledger.error_name == null);
    try testing.expectEqual(runs + 1, Probe.tower_runs);
}

test "skippedMedia leaves out only the leading blocks the restored prefix holds whole" {
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 4 }, .{ .kind = .video, .rows = 2 }, .{ .kind = .image, .rows = 3 } };
    const none = skippedMedia(&blocks, 0);
    try testing.expectEqual(@as(usize, 0), none.blocks);
    try testing.expectEqual(@as(usize, 0), none.rows);
    // A 5-row prefix ends inside the video: it is encoded.
    const straddle = skippedMedia(&blocks, 5);
    try testing.expectEqual(MediaSkip{ .blocks = 1, .images = 1, .videos = 0, .rows = 4 }, straddle);
    try testing.expectEqual(MediaSkip{ .blocks = 2, .images = 1, .videos = 1, .rows = 6 }, skippedMedia(&blocks, 6));
    try testing.expectEqual(MediaSkip{ .blocks = 2, .images = 1, .videos = 1, .rows = 6 }, skippedMedia(&blocks, 8));
    try testing.expectEqual(MediaSkip{ .blocks = 3, .images = 2, .videos = 1, .rows = 9 }, skippedMedia(&blocks, 9));
}

test "a restored prefix lets the encode skip its images, and the rest match a full encode byte for byte" {
    const Probe = struct {
        var tower_runs: usize = 0;
        var billed_images: usize = 0;
        var billed_rows: usize = 0;
        /// One row per `width`, four floats each: the image's first byte, then the row index.
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            tower_runs += 1;
            var data: [64]f32 = undefined;
            const rows: usize = img.width;
            for (0..rows) |r| {
                data[r * 4 + 0] = @floatFromInt(img.pixels[0]);
                data[r * 4 + 1] = @floatFromInt(r);
                data[r * 4 + 2] = @floatFromInt(img.pixels[0] * 3);
                data[r * 4 + 3] = 0.1 * @as(f32, @floatFromInt(img.pixels[0]));
            }
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, @intCast(rows), 4 }, 3, .float32);
        }
        fn available(_: *const ModelConfig) u64 {
            return std.math.maxInt(u64);
        }
        fn bill(_: *const ModelConfig, images: []const chat_mod.ImageData, _: []const chat_mod.VideoData, rows: usize) u64 {
            billed_images = images.len;
            billed_rows = rows;
            return 1;
        }
        fn rowsOf(arr: mlx.mlx_array) []const f32 {
            _ = mlx.mlx_array_eval(arr);
            const shape = mlx.getShape(arr);
            return mlx.mlx_array_data_float32(arr).?[0 .. @as(usize, @intCast(shape[1])) * 4];
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_heads = 1 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.mlx_default_cpu_stream_new() };
    model.vision_encoder = &encoder;
    vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = Probe.available;
    sch.services.vision.encode_bill = Probe.bill;
    defer vision_block_test_hook = null;

    const images = [_]chat_mod.ImageData{
        .{ .pixels = "\x01", .width = 4, .height = 1 },
        .{ .pixels = "\x02", .width = 2, .height = 1 },
        .{ .pixels = "\x03", .width = 3, .height = 1 },
    };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 4 }, .{ .kind = .image, .rows = 2 }, .{ .kind = .image, .rows = 3 } };
    const media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;

    const full = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(full.embeddings.?);
    try testing.expectEqual(@as(usize, 3), Probe.tower_runs);
    try testing.expectEqual(@as(usize, 3), Probe.billed_images);
    try testing.expectEqual(@as(usize, 9), Probe.billed_rows);
    const all_rows = Probe.rowsOf(full.embeddings.?);

    // The first image is inside the 4-row prefix: the tower runs twice and the bill sees two images.
    Probe.tower_runs = 0;
    const tail = try encodeMediaAfterRestore(&sch, &model, &media, 4, .{}, &refusal);
    defer _ = mlx.mlx_array_free(tail.embeddings.?);
    try testing.expectEqual(@as(usize, 2), Probe.tower_runs);
    try testing.expectEqual(@as(usize, 2), Probe.billed_images);
    try testing.expectEqual(@as(usize, 5), Probe.billed_rows);
    try testing.expectEqual(@as(usize, 4), tail.skipped_rows);
    try testing.expectEqualSlices(f32, all_rows[4 * 4 ..], Probe.rowsOf(tail.embeddings.?));

    // The prefix ends inside the second image: it is encoded whole, and the splice resumes at its row 1.
    Probe.tower_runs = 0;
    const straddled = try encodeMediaAfterRestore(&sch, &model, &media, 5, .{}, &refusal);
    defer _ = mlx.mlx_array_free(straddled.embeddings.?);
    try testing.expectEqual(@as(usize, 2), Probe.tower_runs);
    try testing.expectEqual(@as(usize, 4), straddled.skipped_rows);
    try testing.expectEqualSlices(f32, all_rows[4 * 4 ..], Probe.rowsOf(straddled.embeddings.?));

    // A prefix holding every image encodes nothing.
    Probe.tower_runs = 0;
    const covered = try encodeMediaAfterRestore(&sch, &model, &media, 9, .{}, &refusal);
    try testing.expect(covered.embeddings == null);
    try testing.expectEqual(@as(usize, 9), covered.skipped_rows);
    try testing.expectEqual(@as(usize, 0), Probe.tower_runs);
}

test "an encoder on the engine's stream joins its tower's spans there, with no MLX call and no lend" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const Probe = struct {
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            const data = [_]f32{ 1, 2, 3, 4 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
    };
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vision_block_test_hook = Probe.tower;
    defer vision_block_test_hook = null;
    const images = [_]chat_mod.ImageData{ .{ .pixels = "\x01", .width = 1, .height = 1 }, .{ .pixels = "\x02", .width = 2, .height = 1 } };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    const media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;
    const calls_before = mlx.engine.mlxCalls();
    const lends_before = mlx.engine.stats().lends;
    const joined = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(joined.embeddings.?);
    try testing.expectEqual(calls_before, mlx.engine.mlxCalls());
    try testing.expectEqual(lends_before, mlx.engine.stats().lends);
    try testing.expect(mlx.engine.isOurs(joined.embeddings.?) and !mlx.engine.active);
    try testing.expectEqualSlices(c_int, &.{ 1, 2, 4 }, mlx.getShape(joined.embeddings.?));
}

test "undecoded images are decoded a window at a time, freed after their tower call, and a restored prefix never decodes its own" {
    const Probe = struct {
        var live = std.atomic.Value(isize).init(0);
        var peak = std.atomic.Value(isize).init(0);
        var decodes = std.atomic.Value(usize).init(0);
        var fail_id: u8 = 0;
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decodes.fetchAdd(1, .monotonic);
            if (file[0] == fail_id) return null;
            const pixels = allocator.alloc(u8, 1) catch return null;
            pixels[0] = file[0];
            const now = live.fetchAdd(1, .monotonic) + 1;
            _ = peak.fetchMax(now, .monotonic);
            return .{ .pixels = pixels, .width = file[1], .height = 1 };
        }
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            if (img.undecoded) return error.TowerGotAFile;
            var data: [64]f32 = undefined;
            const rows: usize = img.width;
            for (0..rows) |r| {
                data[r * 4 + 0] = @floatFromInt(img.pixels[0]);
                data[r * 4 + 1] = @floatFromInt(r);
                data[r * 4 + 2] = 0;
                data[r * 4 + 3] = 0;
            }
            _ = live.fetchSub(1, .monotonic);
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, @intCast(rows), 4 }, 3, .float32);
        }
        fn available(_: *const ModelConfig) u64 {
            return std.math.maxInt(u64);
        }
        fn rowsOf(arr: mlx.mlx_array) []const f32 {
            _ = mlx.mlx_array_eval(arr);
            const shape = mlx.getShape(arr);
            return mlx.mlx_array_data_float32(arr).?[0 .. @as(usize, @intCast(shape[1])) * 4];
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.mlx_default_cpu_stream_new() };
    model.vision_encoder = &encoder;
    vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = Probe.available;
    sch.services.vision.image_decode = Probe.decode;
    defer vision_block_test_hook = null;

    const n = 20;
    var eager: [n]chat_mod.ImageData = undefined;
    var files: [n]chat_mod.ImageData = undefined;
    var file_bytes: [n][2]u8 = undefined;
    var blocks: [n]MediaBlock = undefined;
    var rows_total: usize = 0;
    for (0..n) |i| {
        const id: u8 = @intCast(i + 1);
        const width: u8 = @intCast(1 + i % 3);
        file_bytes[i] = .{ id, width };
        eager[i] = .{ .pixels = file_bytes[i][0..1], .width = width, .height = 1 };
        files[i] = .{ .pixels = &file_bytes[i], .width = width, .height = 1, .undecoded = true };
        blocks[i] = .{ .kind = .image, .rows = width };
        rows_total += width;
    }
    var refusal: ?MediaRefusal = null;

    const whole = DeferredMedia{ .allocator = testing.allocator, .images = &eager, .videos = &.{}, .blocks = &blocks };
    const want = try encodeMediaAfterRestore(&sch, &model, &whole, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(want.embeddings.?);
    try testing.expectEqual(@as(usize, 0), Probe.decodes.load(.monotonic));

    Probe.live.store(0, .monotonic);
    const lazy = DeferredMedia{ .allocator = testing.allocator, .images = &files, .videos = &.{}, .blocks = &blocks };
    const got = try encodeMediaAfterRestore(&sch, &model, &lazy, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(got.embeddings.?);
    try testing.expectEqualSlices(f32, Probe.rowsOf(want.embeddings.?), Probe.rowsOf(got.embeddings.?));
    try testing.expectEqual(@as(usize, n), Probe.decodes.load(.monotonic));
    try testing.expectEqual(@as(isize, decode_workers), Probe.peak.load(.monotonic));
    try testing.expectEqual(@as(isize, 0), Probe.live.load(.monotonic));

    // The first four images sit inside the restored prefix: their files are never opened.
    var prefix_rows: usize = 0;
    for (blocks[0..4]) |b| prefix_rows += b.rows;
    Probe.decodes.store(0, .monotonic);
    const tail = try encodeMediaAfterRestore(&sch, &model, &lazy, prefix_rows, .{}, &refusal);
    defer _ = mlx.mlx_array_free(tail.embeddings.?);
    try testing.expectEqual(@as(usize, n - 4), Probe.decodes.load(.monotonic));
    try testing.expectEqualSlices(f32, Probe.rowsOf(want.embeddings.?)[prefix_rows * 4 ..], Probe.rowsOf(tail.embeddings.?));

    // A file that will not decode refuses the request by its place in it.
    Probe.fail_id = 7;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &lazy, 0, .{}, &refusal));
    try testing.expect(std.mem.startsWith(u8, refusal.?.text(), "image 7 could not be decoded"));
    try testing.expect(!refusal.?.server_error);
}

test "an encode refused for headroom after the restore names the bill of what it encodes" {
    const Probe = struct {
        fn available(_: *const ModelConfig) u64 {
            return 10;
        }
        fn bill(_: *const ModelConfig, images: []const chat_mod.ImageData, _: []const chat_mod.VideoData, _: usize) u64 {
            return 100 * images.len;
        }
        fn fault(_: *const ModelConfig, images: []const chat_mod.ImageData, _: []const chat_mod.VideoData, _: usize, free: u64) ?MediaRefusal {
            return MediaRefusal.init(false, "{d} images, {d} free", .{ images.len, free });
        }
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            return error.TowerMustNotRun;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_heads = 1 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = Probe.available;
    sch.services.vision.encode_bill = Probe.bill;
    sch.services.vision.fit_fault = Probe.fault;
    defer vision_block_test_hook = null;
    const images = [_]chat_mod.ImageData{ .{ .pixels = "\x01", .width = 4, .height = 1 }, .{ .pixels = "\x02", .width = 2, .height = 1 } };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 4 }, .{ .kind = .image, .rows = 2 } };
    const media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expectEqualStrings("2 images, 10 free", refusal.?.text());
    try testing.expect(!refusal.?.server_error);
    refusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 4, .{}, &refusal));
    try testing.expectEqualStrings("1 images, 10 free", refusal.?.text());
}

test "an encode the engine or MLX refused settles its error: the request gets the refusal's class and the next starts clean" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const Probe = struct {
        var latch: ?[:0]const u8 = null;
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            if (latch) |msg| {
                mlx.latchErrorForTest(msg);
                return error.MlxError;
            }
            const data = [_]f32{ 1, 2, 3, 4 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
    };
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;
    defer mlx.engine.fault.disarm();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vision_block_test_hook = Probe.tower;
    defer vision_block_test_hook = null;
    defer Probe.latch = null;
    const images = [_]chat_mod.ImageData{ .{ .pixels = "\x01", .width = 1, .height = 1 }, .{ .pixels = "\x02", .width = 2, .height = 1 } };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    const media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    var refusal: ?MediaRefusal = null;

    // The two spans take the pool's first two buffers; the join of them takes the third.
    mlx.engine.fault.arm(3);
    try expectError(error.TransientCapExceeded, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expect(!mlx.errorPending());

    mlx.engine.fault.disarm();
    Probe.latch = "[engine] kernel_apply: PoolOverBudget: a buffer of 16 KB with 10 MB held for the pool, 4 MB of it asked by tensors in use, under a limit of 4 MB";
    try expectError(error.TransientCapExceeded, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expect(!mlx.errorPending());

    Probe.latch = "[METAL] Command buffer execution failed: Insufficient Memory";
    try expectError(error.OutOfMemory, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expect(!mlx.errorPending());

    Probe.latch = "[metal] a kernel failed for a reason of its own";
    refusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expectEqualStrings("vision encoding failed: MlxError", refusal.?.text());
    try testing.expect(refusal.?.server_error);
    try testing.expect(!mlx.errorPending());

    Probe.latch = null;
    const served = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(served.embeddings.?);
    try testing.expectEqual(@as(i32, 2), mlx.getShape(served.embeddings.?)[1]);
}

test "a refused encode logs its failure, never an encoded count" {
    const Probe = struct {
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            return error.TowerRefused;
        }
    };
    const path = "/tmp/sushi-vision-refused.log";
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vision_block_test_hook = Probe.tower;
    defer vision_block_test_hook = null;
    const images = [_]chat_mod.ImageData{.{ .pixels = "\x01", .width = 3, .height = 1 }};
    const blocks = [_]MediaBlock{.{ .kind = .image, .rows = 3 }};
    const media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));

    var buf: [2048]u8 = undefined;
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, &buf, buf.len);
    const text = buf[0..if (n > 0) @intCast(n) else 0];
    try testing.expect(std.mem.indexOf(u8, text, "encoded") == null);
    try testing.expect(std.mem.indexOf(u8, text, "Multimodal: the encode of 1 image(s) and 0 video(s), 3 soft tokens, failed after") != null);
}

test "a media encode runs one image or frame group a step, and a cancel between steps frees what it made" {
    // Fake towers whose every call is logged: `i` an image, `v` a video's frame group, `y` the caller's turn between steps.
    const StepProbe = struct {
        var events: [32]u8 = undefined;
        var n_events: usize = 0;
        var made: usize = 0;
        var freed: usize = 0;
        var cancel = std.atomic.Value(bool).init(false);

        fn reset() void {
            n_events = 0;
            made = 0;
            freed = 0;
            cancel.store(false, .release);
        }
        fn note(c: u8) void {
            events[n_events] = c;
            n_events += 1;
        }
        fn trail() []const u8 {
            return events[0..n_events];
        }
        /// One row per call: the block's first pixel and its place in the trail.
        fn row(first: f32) anyerror!mlx.mlx_array {
            made += 1;
            const data = [_]f32{ first, @floatFromInt(n_events), 0, 0 };
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            note('i');
            return row(@floatFromInt(img.pixels[0]));
        }
        fn group(vid: VisionVideoPixels) anyerror!mlx.mlx_array {
            note('v');
            try testing.expectEqual(@as(u32, 1), vid.grid_t);
            return row(std.mem.bytesAsSlice(f32, vid.pixels)[0]);
        }
        fn free(arr: mlx.mlx_array) void {
            freed += 1;
            _ = mlx.mlx_array_free(arr);
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder = VisionEncoder{ .allocator = testing.allocator, .s = mlx.mlx_default_cpu_stream_new() };
    defer _ = mlx.mlx_stream_free(encoder.s);
    model.vision_encoder = &encoder;
    vision_block_test_hook = StepProbe.tower;
    video_group_test_hook = StepProbe.group;
    slot_vision_free_test_hook = StepProbe.free;
    defer {
        vision_block_test_hook = null;
        video_group_test_hook = null;
        slot_vision_free_test_hook = null;
    }
    // Three frame groups of a 1x2 grid, one f32 a patch: each group's first pixel is 10, 20, 30.
    const frames = [_]f32{ 10, 11, 20, 21, 30, 31 };
    const images = [_]chat_mod.ImageData{.{ .pixels = "\x07", .width = 1, .height = 1 }};
    const videos = [_]chat_mod.VideoData{.{ .pixels = std.mem.sliceAsBytes(&frames), .grid_t = 3, .grid_h = 1, .grid_w = 2 }};
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .video, .rows = 3 } };
    const media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &videos, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;

    StepProbe.reset();
    const whole = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(whole.embeddings.?);
    try testing.expectEqualStrings("ivvv", StepProbe.trail());

    // The caller has the thread back after every step, so another request never waits out the whole video.
    StepProbe.reset();
    var encode: MediaEncode = undefined;
    try encode.begin(&sch, &model, &media, 0, .{});
    defer encode.end();
    try testing.expectEqual(@as(u32, 4), encode.stepsLeft());
    while (encode.step() == .more) StepProbe.note('y');
    try testing.expectEqual(@as(u32, 0), encode.stepsLeft());
    const stepped = try encode.finish(&refusal);
    defer _ = mlx.mlx_array_free(stepped.embeddings.?);
    try testing.expectEqualStrings("iyvyvyv", StepProbe.trail());
    try mlx.check(mlx.mlx_array_eval(whole.embeddings.?));
    try mlx.check(mlx.mlx_array_eval(stepped.embeddings.?));
    const a = mlx.mlx_array_data_float32(whole.embeddings.?).?[0..16];
    const b = mlx.mlx_array_data_float32(stepped.embeddings.?).?[0..16];
    for (0..4) |r| try testing.expectEqual(a[r * 4], b[r * 4]);
    try testing.expectEqualSlices(f32, &.{ 7, 10, 20, 30 }, &.{ b[0], b[4], b[8], b[12] });

    // The client leaves after the second step: the frame groups after it are never encoded.
    StepProbe.reset();
    var left: MediaEncode = undefined;
    try left.begin(&sch, &model, &media, 0, .{ .cancel = &StepProbe.cancel });
    defer left.end();
    try testing.expectEqual(EncodeRun.Step.more, left.step());
    try testing.expectEqual(EncodeRun.Step.more, left.step());
    try testing.expectEqual(@as(u32, 2), left.stepsLeft());
    StepProbe.cancel.store(true, .release);
    try testing.expectEqual(EncodeRun.Step.done, left.step());
    try expectError(error.Cancelled, left.finish(&refusal));
    try testing.expectEqualStrings("iv", StepProbe.trail());
    try testing.expectEqual(@as(usize, 2), StepProbe.made);
    try testing.expectEqual(StepProbe.made, StepProbe.freed);
    try testing.expect(refusal == null);
}

test "EncodeRun.step checks cancellation before opening headroom gate and frees window on fail" {
    const Probe = struct {
        var available_calls: usize = 0;
        fn available(_: *const ModelConfig) u64 {
            available_calls += 1;
            return 0;
        }
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            return error.TowerMustNotRun;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = Probe.available;
    defer vision_block_test_hook = null;

    var cancel = std.atomic.Value(bool).init(true);
    const pixels = [_]VisionImagePixels{.{ .pixels = &.{}, .width = 1, .height = 1 }};
    var req = VisionEncodeRequest{
        .model = &model,
        .images = &pixels,
        .bill_bytes = 100,
        .steps = .{ .cancel = &cancel },
        .allocator = testing.allocator,
    };
    Probe.available_calls = 0;
    var run = EncodeRun.begin(&sch, &req);
    defer run.end();
    defer if (req.error_name) |e| testing.allocator.free(e);
    // Simulate a live decoded image slot and media buffer held on the cursor before fail().
    run.window.slots[0] = .{ .pixels = try testing.allocator.alloc(u8, 4), .width = 1, .height = 1 };
    run.window.len = 1;
    var media_freed: usize = 0;
    const FreeProbe = struct {
        var count: *usize = undefined;
        fn free(_: mlx.mlx_array) void {
            count.* += 1;
        }
    };
    FreeProbe.count = &media_freed;
    slot_vision_free_test_hook = FreeProbe.free;
    defer slot_vision_free_test_hook = null;
    run.media = .{ .ctx = @ptrFromInt(1) };

    try testing.expectEqual(EncodeRun.Step.done, run.step());
    try testing.expectEqualStrings(encode_cancelled_error, req.error_name orelse return error.TestExpectedCancelled);
    try testing.expectEqual(@as(usize, 0), Probe.available_calls);
    // fail() must release media and decode window immediately without waiting for end().
    try testing.expect(run.media == null);
    try testing.expectEqual(@as(usize, 1), media_freed);
    try testing.expectEqual(@as(usize, 0), run.window.len);
    try testing.expect(run.window.slots[0] == null);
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
        .decode = Probe.decode,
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
        .decode = Probe.decode,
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

    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    sch.services.vision.image_decode = Probe.decode;

    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_patch = 16, .qv_temporal_patch = 2 };
    var encoder = VisionEncoder{
        .allocator = testing.allocator,
        .s = mlx.engine.stream(),
        .emb_cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 65536),
    };
    defer encoder.emb_cache.deinit();

    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = &encoder;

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
    const media1 = DeferredMedia{ .allocator = testing.allocator, .images = &imgs1, .videos = &.{}, .blocks = &blocks1 };
    var refusal: ?MediaRefusal = null;
    var enc1: MediaEncode = undefined;
    try enc1.begin(&sch, &model, &media1, 0, .{});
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
    const media2 = DeferredMedia{ .allocator = testing.allocator, .images = &imgs2, .videos = &vids2, .blocks = &blocks2 };
    var enc2: MediaEncode = undefined;
    try enc2.begin(&sch, &model, &media2, 0, .{});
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
    var enc3: MediaEncode = undefined;
    try enc3.begin(&sch, &model, &media2, 0, .{ .cancel = &cancel });
    defer enc3.end();
    try testing.expectEqual(EncodeRun.Step.more, enc3.step());
    cancel.store(true, .release);
    try testing.expectEqual(EncodeRun.Step.done, enc3.step());
    try expectError(error.Cancelled, enc3.finish(&refusal));
    try testing.expect(!mlx.errorPending());
}
