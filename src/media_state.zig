//! Lightweight shared media state, refusal type, and vision hook signatures.
//!
//! Imports ONLY `std`, `shared_cell`, `log`, `model`, and `chat` so `shared_all.zig`,
//! `scheduler/services.zig`, `server_state.zig`, `media.o`, `host.o`, `engine.o`, and `bento`
//! never pull `request_media.zig`, `vision_queue.zig`, `scheduler/*`, or `stb`/`webp`.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const chat_mod = @import("text_chat.zig").chat;

/// Most image decodes that run at once, and so most decoded images the host holds for one request.
pub const decode_workers: usize = 8;

/// Soft ceiling on decoded patch bytes held simultaneously inside one `ImageDecodeWindow`.
pub const decode_window_max_bytes: u64 = 128 * 1024 * 1024;

/// Maximum orphaned vision embedding arrays buffered for inference-thread teardown.
pub const orphan_vision_cap: usize = 16;

/// The `VisionEncodeRequest.error_name` of an encode whose bill no longer fits when its turn comes.
pub const vision_headroom_error = "VisionHeadroomExceeded";

/// The `VisionEncodeRequest.error_name` of an image whose file would not decode.
pub const image_undecodable_error = "ImageUndecodable";

/// The `VisionEncodeRequest.error_name` of an encode its `EncodeSteps.cancel` stopped.
pub const encode_cancelled_error = "Cancelled";

/// Process-wide ceiling on concurrent transient source decode bytes across all worker threads.
pub const MAX_CONCURRENT_DECODE_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum concurrent `keyMedia` decode windows running before scheduler admission.
pub const MAX_CONCURRENT_KEY_WINDOWS: usize = 2;

/// Client-facing or server-side failure from multimodal validation or encoding.
pub const MediaFault = struct {
    server_error: bool = false,
    buf: [640]u8 = undefined,
    len: usize = 0,

    pub fn init(server_error: bool, comptime fmt: []const u8, args: anytype) MediaFault {
        var f: MediaFault = .{ .server_error = server_error };
        f.len = (std.fmt.bufPrint(&f.buf, fmt, args) catch blk: {
            log.warn("[media] a refusal of {d} bytes is past its {d}-byte store: the client reads its start\n", .{ std.fmt.count(fmt, args), f.buf.len });
            break :blk @as([]u8, &f.buf);
        }).len;
        return f;
    }

    pub fn text(self: *const MediaFault) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn status(self: *const MediaFault) []const u8 {
        return if (self.server_error) "500 Internal Server Error" else "400 Bad Request";
    }

    pub fn code(self: *const MediaFault) u16 {
        return if (self.server_error) 500 else 400;
    }

    pub fn errorType(self: *const MediaFault) []const u8 {
        return if (self.server_error) "server_error" else "invalid_request_error";
    }
};

pub const MediaRefusal = MediaFault;

pub const VisionEncodeAvailableFn = *const fn (config: *const model_mod.ModelConfig) callconv(.c) u64;
pub const VisionImageDecodeFn = *const fn (allocator: *const std.mem.Allocator, encoded_ptr: [*]const u8, encoded_len: usize, config: *const model_mod.ModelConfig, out: *chat_mod.ImageData) callconv(.c) bool;
pub const VisionEncodeBillFn = *const fn (config: *const model_mod.ModelConfig, images_ptr: [*]const chat_mod.ImageData, images_len: usize, videos_ptr: [*]const chat_mod.VideoData, videos_len: usize, rows: usize) callconv(.c) u64;
pub const VisionFitFaultFn = *const fn (config: *const model_mod.ModelConfig, images_ptr: [*]const chat_mod.ImageData, images_len: usize, videos_ptr: [*]const chat_mod.VideoData, videos_len: usize, rows: usize, available: u64, out: *MediaRefusal) callconv(.c) bool;

/// Multimodal image decode and vision encode budget/fit hooks.
pub const VisionHooks = struct {
    encode_available: ?VisionEncodeAvailableFn = null,
    image_decode: ?VisionImageDecodeFn = null,
    encode_bill: ?VisionEncodeBillFn = null,
    fit_fault: ?VisionFitFaultFn = null,

    pub fn withDefaults(self: VisionHooks, defaults: VisionHooks) VisionHooks {
        return .{
            .encode_available = self.encode_available orelse defaults.encode_available,
            .image_decode = self.image_decode orelse defaults.image_decode,
            .encode_bill = self.encode_bill orelse defaults.encode_bill,
            .fit_fault = self.fit_fault orelse defaults.fit_fault,
        };
    }

    pub fn wrapEncodeAvailable(comptime f: fn (*const model_mod.ModelConfig) u64) VisionEncodeAvailableFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig) callconv(.c) u64 {
                return f(config);
            }
        }.call;
    }

    pub fn wrapImageDecode(comptime f: fn (std.mem.Allocator, []const u8, *const model_mod.ModelConfig) ?chat_mod.ImageData) VisionImageDecodeFn {
        return struct {
            fn call(allocator: *const std.mem.Allocator, encoded_ptr: [*]const u8, encoded_len: usize, config: *const model_mod.ModelConfig, out: *chat_mod.ImageData) callconv(.c) bool {
                if (f(allocator.*, encoded_ptr[0..encoded_len], config)) |img| {
                    out.* = img;
                    return true;
                }
                return false;
            }
        }.call;
    }

    pub fn wrapEncodeBill(comptime f: fn (*const model_mod.ModelConfig, []const chat_mod.ImageData, []const chat_mod.VideoData, usize) u64) VisionEncodeBillFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, images_ptr: [*]const chat_mod.ImageData, images_len: usize, videos_ptr: [*]const chat_mod.VideoData, videos_len: usize, rows: usize) callconv(.c) u64 {
                return f(config, images_ptr[0..images_len], videos_ptr[0..videos_len], rows);
            }
        }.call;
    }

    pub fn wrapFitFault(comptime f: fn (*const model_mod.ModelConfig, []const chat_mod.ImageData, []const chat_mod.VideoData, usize, u64) ?MediaRefusal) VisionFitFaultFn {
        return struct {
            fn call(config: *const model_mod.ModelConfig, images_ptr: [*]const chat_mod.ImageData, images_len: usize, videos_ptr: [*]const chat_mod.VideoData, videos_len: usize, rows: usize, available: u64, out: *MediaRefusal) callconv(.c) bool {
                if (f(config, images_ptr[0..images_len], videos_ptr[0..videos_len], rows, available)) |fault| {
                    out.* = fault;
                    return true;
                }
                return false;
            }
        }.call;
    }

    pub inline fn callImageDecode(f: VisionImageDecodeFn, allocator: std.mem.Allocator, encoded: []const u8, config: *const model_mod.ModelConfig) ?chat_mod.ImageData {
        var out: chat_mod.ImageData = undefined;
        if (!f(&allocator, encoded.ptr, encoded.len, config, &out)) return null;
        return out;
    }

    pub inline fn callEncodeBill(f: VisionEncodeBillFn, config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize) u64 {
        return f(config, images.ptr, images.len, videos.ptr, videos.len, rows);
    }

    pub inline fn callFitFault(f: VisionFitFaultFn, config: *const model_mod.ModelConfig, images: []const chat_mod.ImageData, videos: []const chat_mod.VideoData, rows: usize, available: u64) ?MediaRefusal {
        var out: MediaRefusal = undefined;
        if (!f(config, images.ptr, images.len, videos.ptr, videos.len, rows, available, &out)) return null;
        return out;
    }
};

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
    max_workers: usize = decode_workers,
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

pub const KeyWindowGate = struct {
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    active: usize = 0,
    max_active: usize = MAX_CONCURRENT_KEY_WINDOWS,

    pub fn acquire(self: *KeyWindowGate) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (self.active >= self.max_active) self.cv.waitUncancelable(io, &self.mu);
        self.active += 1;
    }

    pub fn release(self: *KeyWindowGate) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.active -= 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);
    }
};

/// Process-wide ceiling on decoded image pixel bytes retained between `keyMedia` and `MediaEncode`.
/// Never blocks: when full, callers skip retaining and fall back to decoding on the inference thread.
pub const RetainedDecodedBudget = struct {
    bytes: std.atomic.Value(u64) = .init(0),
    max_bytes: std.atomic.Value(u64) = .init(decode_window_max_bytes),

    pub fn hasRoom(self: *const RetainedDecodedBudget) bool {
        return self.bytes.load(.monotonic) < self.max_bytes.load(.monotonic);
    }

    pub fn tryAcquire(self: *RetainedDecodedBudget, n: u64) bool {
        if (n == 0) return true;
        const limit = self.max_bytes.load(.monotonic);
        var cur = self.bytes.load(.monotonic);
        while (true) {
            const next = std.math.add(u64, cur, n) catch return false;
            if (next > limit) return false;
            if (self.bytes.cmpxchgWeak(cur, next, .acq_rel, .monotonic)) |actual| {
                cur = actual;
            } else {
                return true;
            }
        }
    }

    pub fn release(self: *RetainedDecodedBudget, n: u64) void {
        if (n == 0) return;
        const prev = self.bytes.fetchSub(n, .release);
        std.debug.assert(prev >= n);
    }

    pub fn used(self: *const RetainedDecodedBudget) u64 {
        return self.bytes.load(.acquire);
    }
};

pub const SharedState = struct {
    media_decode_gate: DecodeGate = .{},
    key_window_gate: KeyWindowGate = .{},
    retained_decoded_budget: RetainedDecodedBudget = .{},
};

pub const state_cell = shared_cell.SharedOwned(.media, SharedState, "request_media_state", .{});

pub inline fn shared() *SharedState {
    return state_cell.get();
}
