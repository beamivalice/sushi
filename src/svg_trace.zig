//! Specialist `POST /v1/svg/trace` HTTP endpoint for `baidu/Unlimited-SVG`.
//!
//! Inputs (no `multipart/form-data`, no host `image_path`):
//!   1. `Content-Type: image/png | image/jpeg | image/webp | image/gif | image/bmp`:
//!      raw image bytes in body; parameters via query string (`?mode=exact|photo&temperature=...&max_tokens=...&allow_partial=0`).
//!   2. `Content-Type: application/json`:
//!      `{ "model"?, "image": "data:image/...;base64,...", "mode"?: "exact"|"photo", "temperature"?, "max_tokens"?, "allow_partial"? }`.
//!
//! Response negotiation (`Accept` header):
//!   - `Accept: image/svg+xml`: `200 OK` raw `<svg ...>...</svg>` with CSP sandbox + `X-Sushi-*` headers when valid & untruncated;
//!     otherwise `422 Unprocessable Entity` JSON (unless `allow_partial=true`).
//!   - Default (`application/json`): structured JSON with `svg`, `valid_xml`, `truncated`, `finish_reason`, `viewBox`, `canvas`, `elements`, `usage`.
const std = @import("std");
const http = @import("http.zig");
const http_conn = @import("http_conn.zig");
const server_state = @import("server_state.zig");
const request_media = @import("request_media.zig");
const request_admission = @import("request_admission.zig");
const generation_stream = @import("generation_stream.zig");
const model_registry_mod = @import("model_registry.zig");
const arch_config = @import("arch/config.zig");
const arch_media = @import("arch/media.zig");
const chat_mod = @import("chat.zig");
const sampler = @import("sampler.zig");
const vision_queue = @import("vision_queue.zig");
const vision_common = @import("vision_common.zig");
const json_text = @import("text/json_text.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const svg_validate = @import("svg_validate.zig");

const Conn = http_conn.Conn;
const LoadedModel = model_registry_mod.LoadedModel;

pub const DEFAULT_MAX_TOKENS: u32 = 30000;

/// Case-insensitive lookup of an HTTP header value inside the raw header block.
pub fn findHeader(headers: []const u8, name: []const u8) ?[]const u8 {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next(); // request line
    while (lines.next()) |line| {
        if (line.len == 0) break;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(key, name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

pub fn contentTypeMedia(ct: ?[]const u8) []const u8 {
    const raw = ct orelse return "";
    const semi = std.mem.indexOfScalar(u8, raw, ';') orelse raw.len;
    return std.mem.trim(u8, raw[0..semi], " \t");
}

pub fn isRawImageContentType(ct: ?[]const u8) bool {
    const media = contentTypeMedia(ct);
    return std.ascii.startsWithIgnoreCase(media, "image/");
}

pub fn isMultipartContentType(ct: ?[]const u8) bool {
    const media = contentTypeMedia(ct);
    return std.ascii.startsWithIgnoreCase(media, "multipart/");
}

fn wantsSvgXml(headers: []const u8) bool {
    const accept = findHeader(headers, "accept") orelse return false;
    return std.ascii.findIgnoreCase(accept, "image/svg+xml") != null;
}

fn queryParam(raw_path: []const u8, key: []const u8) ?[]const u8 {
    const qpos = std.mem.indexOfScalar(u8, raw_path, '?') orelse return null;
    var it = std.mem.splitScalar(u8, raw_path[qpos + 1 ..], '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (http.queryNameEql(pair[0..eq], key)) return pair[eq + 1 ..];
    }
    return null;
}

fn parseBoolStr(s: []const u8) bool {
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes");
}

const TraceMode = enum { exact, photo };

fn parseModeStr(s: []const u8) ?TraceMode {
    if (std.ascii.eqlIgnoreCase(s, "exact")) return .exact;
    if (std.ascii.eqlIgnoreCase(s, "photo")) return .photo;
    return null;
}

fn decodeBase64DataUrl(allocator: std.mem.Allocator, url: []const u8) ?[]u8 {
    if (!std.mem.startsWith(u8, url, "data:image/")) return null;
    const sep = std.mem.indexOf(u8, url, ";base64,") orelse return null;
    const b64 = url[sep + 8 ..];
    if (b64.len == 0) return null;
    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return null;
    const out = allocator.alloc(u8, decoded_len) catch return null;
    std.base64.standard.Decoder.decode(out, b64) catch {
        allocator.free(out);
        return null;
    };
    return out;
}

pub fn handleSvgTrace(
    allocator: std.mem.Allocator,
    stream: *Conn,
    raw_path: []const u8,
    headers: []const u8,
    body: []const u8,
    lm: *LoadedModel,
) !void {
    const config = lm.config.?;
    const tok = lm.tokenizer.?;
    if (!arch_config.fact(config, "svg_trace_specialist")) {
        log.warn("POST /v1/svg/trace -> 400 (model '{s}' is not an SVG trace specialist)\n", .{lm.id});
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Selected model does not support /v1/svg/trace; load Unlimited-SVG", 400);
        return;
    }

    const ct = findHeader(headers, "content-type");
    if (isMultipartContentType(ct)) {
        log.warn("POST /v1/svg/trace -> 415 (multipart/form-data unsupported)\n", .{});
        try http_conn.sendErrorResponse(allocator, stream, "415 Unsupported Media Type", "invalid_request_error", "multipart/form-data is not supported; send raw Content-Type: image/* bytes or application/json", 415);
        return;
    }

    var mode: TraceMode = .exact;
    var temp_override: ?f32 = null;
    var max_tokens_req: u32 = DEFAULT_MAX_TOKENS;
    var seed_opt: ?u64 = null;
    var allow_partial: bool = false;
    var raw_img_owned: ?[]u8 = null;
    defer if (raw_img_owned) |b| allocator.free(b);
    var raw_img: []const u8 = &.{};

    if (isRawImageContentType(ct)) {
        if (body.len == 0) {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Empty image body", 400);
            return;
        }
        raw_img = body;
        if (queryParam(raw_path, "mode")) |m| {
            mode = parseModeStr(m) orelse {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid mode (expected 'exact' or 'photo')", 400);
                return;
            };
        }
        if (queryParam(raw_path, "temperature")) |ts| {
            const t = std.fmt.parseFloat(f32, ts) catch {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid temperature query parameter", 400);
                return;
            };
            if (!std.math.isFinite(t) or t < 0.0 or t > 2.0) {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "temperature must be between 0.0 and 2.0", 400);
                return;
            }
            temp_override = t;
        }
        if (queryParam(raw_path, "max_tokens")) |ms| {
            const parsed_mt = std.fmt.parseInt(u32, ms, 10) catch {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid max_tokens query parameter", 400);
                return;
            };
            if (parsed_mt == 0) {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'max_tokens' must be a positive integer", 400);
                return;
            }
            max_tokens_req = parsed_mt;
        }
        if (queryParam(raw_path, "seed")) |ss| {
            seed_opt = std.fmt.parseInt(u64, ss, 10) catch {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid seed query parameter", 400);
                return;
            };
        }
        if (queryParam(raw_path, "allow_partial")) |ap| {
            allow_partial = parseBoolStr(ap);
        }
    } else {
        // application/json
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid JSON body (or send raw Content-Type: image/* bytes)", 400);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Request body must be a JSON object", 400);
            return;
        }
        const root = parsed.value.object;
        if (root.get("image_path") != null) {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "HTTP endpoints never read local filesystem paths; send raw image/* bytes or a base64 data URL in 'image'", 400);
            return;
        }
        const img_val = root.get("image") orelse {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'image' (base64 data URL) is required", 400);
            return;
        };
        if (img_val != .string) {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'image' must be a base64 data URL string", 400);
            return;
        }
        raw_img_owned = decodeBase64DataUrl(allocator, img_val.string) orelse {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'image' must be a valid base64 data URL (data:image/png|jpeg|webp|gif|bmp;base64,...)", 400);
            return;
        };
        raw_img = raw_img_owned.?;

        if (root.get("mode")) |mv| {
            if (mv != .string) {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'mode' must be 'exact' or 'photo'", 400);
                return;
            }
            mode = parseModeStr(mv.string) orelse {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Invalid mode (expected 'exact' or 'photo')", 400);
                return;
            };
        }
        if (root.get("temperature")) |tv| {
            const t: f32 = switch (tv) {
                .float => |f| @floatCast(f),
                .integer => |i| @floatFromInt(i),
                else => {
                    try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'temperature' must be a number", 400);
                    return;
                },
            };
            if (!std.math.isFinite(t) or t < 0.0 or t > 2.0) {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "temperature must be between 0.0 and 2.0", 400);
                return;
            }
            temp_override = t;
        }
        if (root.get("max_tokens")) |mv| {
            if (mv != .integer or mv.integer <= 0) {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'max_tokens' must be a positive integer", 400);
                return;
            }
            max_tokens_req = std.math.cast(u32, mv.integer) orelse DEFAULT_MAX_TOKENS;
        }
        if (root.get("seed")) |sv| {
            if (sv != .integer or sv.integer < 0) {
                try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "'seed' must be a non-negative integer", 400);
                return;
            }
            seed_opt = @intCast(sv.integer);
        }
        if (root.get("allow_partial")) |ap| {
            if (ap == .bool) allow_partial = ap.bool;
        }
    }

    // Validate header (EXIF-transposed dimensions) before allocating decode/GPU buffers.
    const dims = request_media.imageHeaderSize(raw_img) orelse {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "Image payload is unreadable or exceeds supported dimensions", 400);
        return;
    };
    const canvas_side: u32 = if (config.qv_max_pixels > 0) @intCast(std.math.sqrt(config.qv_max_pixels)) else 2048;
    const patch_sz: u32 = @max(config.qv_patch, 1);
    const grid_side: u32 = canvas_side / patch_sz;
    const canvas = vision_common.computeCanvasGeometry(dims.w, dims.h, canvas_side);

    // Build exact Unlimited-SVG prompt: [BOS=0] + [1057 * image_token_id] + encode(" SVG:")
    const vp = arch_media.preproc(config);
    const n_img_toks = arch_media.imageRows(config, vp.merge, grid_side, grid_side);
    const suffix_ids = try tok.encode(allocator, " SVG:");
    defer allocator.free(suffix_ids);

    var prompt_ids = try allocator.alloc(u32, 1 + n_img_toks + suffix_ids.len);
    defer allocator.free(prompt_ids);
    prompt_ids[0] = config.bos_token_id orelse 0;
    @memset(prompt_ids[1 .. 1 + n_img_toks], config.image_token_id);
    @memcpy(prompt_ids[1 + n_img_toks ..], suffix_ids);

    const ctx_cap: u32 = if (config.max_position_embeddings > 0) config.max_position_embeddings else 32768;
    const room: u32 = if (ctx_cap > prompt_ids.len) ctx_cap - @as(u32, @intCast(prompt_ids.len)) else 1;
    const effective_max_tokens: u32 = @max(@as(u32, 1), @min(max_tokens_req, room));

    const effective_temp: f32 = temp_override orelse switch (mode) {
        .exact => 0.0,
        .photo => 0.6,
    };
    const sampling = sampler.SamplingParams{
        .temperature = effective_temp,
        .top_p = 1.0,
        .top_k = 0,
        .seed = seed_opt,
    };

    // Build DeferredMedia holding compressed bytes (`undecoded = true`) decoded on the inference thread.
    // `img_copy` stays owned by this handler (freed via `defer` after `nonStreamingViaScheduler` finishes);
    // `dm` ownership transfers unconditionally to `Scheduler.submit` via `nonStreamingViaScheduler`.
    const img_copy = if (raw_img_owned) |owned| blk: {
        raw_img_owned = null;
        break :blk owned;
    } else try allocator.dupe(u8, raw_img);
    defer allocator.free(img_copy);
    var dm_owned: ?*vision_queue.DeferredMedia = blk: {
        const dm = try allocator.create(vision_queue.DeferredMedia);
        errdefer allocator.destroy(dm);
        const imgs = try allocator.alloc(chat_mod.ImageData, 1);
        errdefer allocator.free(imgs);
        const vids = try allocator.alloc(chat_mod.VideoData, 0);
        errdefer allocator.free(vids);
        const blks = try allocator.alloc(vision_queue.MediaBlock, 1);
        errdefer allocator.free(blks);
        imgs[0] = .{
            .pixels = img_copy,
            .width = canvas_side,
            .height = canvas_side,
            .grid_h = grid_side,
            .grid_w = grid_side,
            .undecoded = true,
        };
        blks[0] = .{ .kind = .image, .rows = n_img_toks };
        dm.* = .{
            .allocator = allocator,
            .images = imgs,
            .videos = vids,
            .blocks = blks,
        };
        break :blk dm;
    };
    defer if (dm_owned) |d| d.deinit();

    const req_id = request_admission.takeRequestId();
    const eos_slice = config.eos_token_ids[0..@max(config.num_eos_tokens, 1)];
    const sw = io_util.Stopwatch.init(stream.io);
    const dm_hand = dm_owned;
    dm_owned = null;
    const res = generation_stream.nonStreamingViaScheduler(
        allocator,
        server_state.global_scheduler.?,
        lm,
        tok,
        prompt_ids,
        prompt_ids,
        effective_max_tokens,
        sampling,
        eos_slice,
        0,
        false,
        false,
        false,
        false,
        false,
        request_admission.getTimeoutNs(),
        dm_hand,
        &.{},
        0,
        .{},
        null,
        stream,
        .{},
        null,
        req_id,
    ) catch |err| switch (err) {
        error.Cancelled => return,
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            log.warn("POST /v1/svg/trace -> error ({s})\n", .{@errorName(err)});
            try generation_stream.sendGenerationError(allocator, stream, err, .openai);
            return;
        },
    };
    defer res.deinit(allocator);
    if (std.mem.eql(u8, res.finish_reason, "client_disconnect")) {
        log.info("  <- {d}+{d} tokens [client_disconnect] req={d}\n", .{ res.prompt_tokens, res.completion_tokens, req_id });
        return;
    }

    const elapsed_ns = sw.read();
    const elapsed_ms: u64 = elapsed_ns / std.time.ns_per_ms;
    const tok_per_sec: f64 = if (elapsed_ns > 0)
        @as(f64, @floatFromInt(res.completion_tokens)) / (@as(f64, @floatFromInt(elapsed_ns)) / 1e9)
    else
        0.0;
    const hit_length = std.mem.eql(u8, res.finish_reason, "length");
    const analysis = svg_validate.analyze(res.text, hit_length);

    if (wantsSvgXml(headers)) {
        if ((analysis.valid_xml and !analysis.truncated) or (allow_partial and analysis.svg != null)) {
            const payload = analysis.svg.?;
            var hdr_buf: [512]u8 = undefined;
            const extra = std.fmt.bufPrint(
                &hdr_buf,
                "Content-Disposition: attachment; filename=\"trace.svg\"\r\n" ++
                    "X-Content-Type-Options: nosniff\r\n" ++
                    "Content-Security-Policy: sandbox; default-src 'none'\r\n" ++
                    "X-Sushi-Tokens: {d}\r\n" ++
                    "X-Sushi-Elapsed-Ms: {d}\r\n" ++
                    "X-Sushi-Request-Id: {d}\r\n",
                .{ res.completion_tokens, elapsed_ms, req_id },
            ) catch "";
            try http_conn.sendResponseWithHeaders(stream, "200 OK", "image/svg+xml; charset=utf-8", payload, extra);
            return;
        }
        // Never return 200 OK on truncated/invalid XML for Accept: image/svg+xml.
        const err_code: []const u8 = switch (analysis.err) {
            .xxe_forbidden => "xxe_forbidden",
            .truncated => "svg_truncated",
            else => if (analysis.truncated) "svg_truncated" else "invalid_svg_xml",
        };
        const err_body = try http.formatSvgValidationError(allocator, err_code, analysis.truncated, res.finish_reason, res.text);
        defer allocator.free(err_body);
        var hdr_buf: [128]u8 = undefined;
        const extra = std.fmt.bufPrint(&hdr_buf, "X-Sushi-Request-Id: {d}\r\n", .{req_id}) catch "";
        try http_conn.sendResponseWithHeaders(stream, "422 Unprocessable Entity", "application/json", err_body, extra);
        return;
    }

    // Default: application/json
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    const ok_svg = analysis.valid_xml and !analysis.truncated;
    try out.appendSlice(allocator, "{\"svg\":");
    if (ok_svg) {
        try out.print(allocator, "{f}", .{json_text.Str{ .s = analysis.svg.? }});
    } else if (allow_partial and analysis.svg != null) {
        try out.print(allocator, "{f}", .{json_text.Str{ .s = analysis.svg.? }});
    } else {
        try out.appendSlice(allocator, "null");
        try out.print(allocator, ",\"partial_svg\":{f}", .{json_text.Str{ .s = res.text }});
    }
    try out.print(
        allocator,
        ",\"valid_xml\":{s},\"truncated\":{s},\"finish_reason\":{f},\"viewBox\":",
        .{
            if (analysis.valid_xml) "true" else "false",
            if (analysis.truncated) "true" else "false",
            json_text.Str{ .s = res.finish_reason },
        },
    );
    if (analysis.view_box) |vb| {
        try out.print(allocator, "{f}", .{json_text.Str{ .s = vb }});
    } else {
        try out.appendSlice(allocator, "null");
    }
    const elem_total: usize = analysis.elements.path + analysis.elements.rect + analysis.elements.circle +
        analysis.elements.ellipse + analysis.elements.line + analysis.elements.polyline +
        analysis.elements.polygon + analysis.elements.text + analysis.elements.g;
    const usage_json = try generation_stream.formatChatUsage(allocator, res.prompt_tokens, res.completion_tokens, res.cached_tokens, "");
    defer allocator.free(usage_json);
    const timings_json = try generation_stream.formatTimingsObject(allocator, res.prompt_tokens, res.cached_tokens, res.completion_tokens, res.prefill_ns, res.decode_ns, 0);
    defer allocator.free(timings_json);
    try out.print(
        allocator,
        ",\"model\":{f},\"element_count\":{d}," ++
            "\"canvas\":{{\"orig_w\":{d},\"orig_h\":{d},\"pad_x\":{d},\"pad_y\":{d},\"content_w\":{d},\"content_h\":{d}}}," ++
            "\"elements\":{{\"path\":{d},\"rect\":{d},\"circle\":{d},\"ellipse\":{d},\"line\":{d},\"polyline\":{d},\"polygon\":{d},\"text\":{d},\"g\":{d}}}," ++
            "\"elapsed_ms\":{d},\"tok_per_sec\":{d:.1},\"usage\":{s},\"timings\":{s}}}",
        .{
            json_text.Str{ .s = lm.id }, elem_total,
            canvas.orig_w,        canvas.orig_h,        canvas.pad_x,          canvas.pad_y,
            canvas.content_w,     canvas.content_h,     analysis.elements.path, analysis.elements.rect,
            analysis.elements.circle, analysis.elements.ellipse, analysis.elements.line, analysis.elements.polyline,
            analysis.elements.polygon, analysis.elements.text, analysis.elements.g,
            elapsed_ms,           tok_per_sec,          usage_json,            if (timings_json.len > 0) timings_json else "{}",
        },
    );
    var hdr_buf: [128]u8 = undefined;
    const extra = std.fmt.bufPrint(&hdr_buf, "X-Sushi-Request-Id: {d}\r\n", .{req_id}) catch "";
    try http_conn.sendResponseWithHeaders(stream, "200 OK", "application/json", out.items, extra);
}
