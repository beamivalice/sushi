//! `sushi mcp`: Stdio JSON-RPC 2.0 MCP server for agentic image-to-SVG workflows.
//!
//! Security & architecture (locked in unlimited-svg-design.md):
//! - Stdio transport ONLY (no HTTP `/mcp`).
//! - Workspace-confined filesystem reads (`repl_tools.confinePath`) and atomic writes
//!   (`repl_tools.confineWriteTarget` + temp+rename) so `sushi serve` stays 100% filesystem-blind.
//! - Context-safe `image_to_svg` tool: `output_path` is REQUIRED and inline `return_svg` defaults to
//!   `false` (hard-capped at 32 KiB even when true) so 500 KB SVGs never blow up agent context.
//! - Async cancellation: main reader loop immediately services `ping`/`tools/list`/`notifications/cancelled`,
//!   shutting down the worker's loopback HTTP socket on `notifications/cancelled` or stdin EOF.
const std = @import("std");
const http = @import("http.zig");
const repl_tools = @import("repl_tools.zig");
const json_text = @import("text/json_text.zig");
const svg_client = @import("svg_http_client.zig");

pub const MAX_INLINE_SVG_BYTES: usize = 32 * 1024;
pub const MAX_IMAGE_FILE_BYTES: usize = 64 * 1024 * 1024;

pub const McpOptions = struct {
    url: []const u8 = "http://127.0.0.1:12345",
    root: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
};

const ActiveCall = struct {
    id_key: []u8,
    slot: *svg_client.CancelSlot,
};

const ServerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    root: []const u8,
    api_key: ?[]const u8,
    stdout_mu: std.Io.Mutex = .init,
    calls_mu: std.Io.Mutex = .init,
    active_calls: std.ArrayList(ActiveCall) = .empty,
    workers_mu: std.Io.Mutex = .init,
    workers_done: std.Io.Condition = .init,
    active_workers: usize = 0,

    fn workerEnter(self: *ServerCtx) void {
        self.workers_mu.lockUncancelable(self.io);
        defer self.workers_mu.unlock(self.io);
        self.active_workers += 1;
    }

    fn workerLeave(self: *ServerCtx) void {
        self.workers_mu.lockUncancelable(self.io);
        self.active_workers -= 1;
        const done = self.active_workers == 0;
        self.workers_mu.unlock(self.io);
        if (done) self.workers_done.broadcast(self.io);
    }

    fn waitAllWorkers(self: *ServerCtx) void {
        self.workers_mu.lockUncancelable(self.io);
        defer self.workers_mu.unlock(self.io);
        while (self.active_workers > 0) {
            self.workers_done.waitUncancelable(self.io, &self.workers_mu);
        }
    }

    fn writeLine(self: *ServerCtx, line: []const u8) void {
        self.stdout_mu.lockUncancelable(self.io);
        defer self.stdout_mu.unlock(self.io);
        var buf: [8192]u8 = undefined;
        var w = std.Io.File.stdout().writerStreaming(self.io, &buf);
        w.interface.writeAll(line) catch {};
        w.interface.writeByte('\n') catch {};
        w.interface.flush() catch {};
    }

    fn registerCall(self: *ServerCtx, id_key: []const u8, slot: *svg_client.CancelSlot) !void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        const dup = try self.allocator.dupe(u8, id_key);
        errdefer self.allocator.free(dup);
        try self.active_calls.append(self.allocator, .{ .id_key = dup, .slot = slot });
    }

    fn unregisterCall(self: *ServerCtx, id_key: []const u8) void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        for (self.active_calls.items, 0..) |c, i| {
            if (std.mem.eql(u8, c.id_key, id_key)) {
                self.allocator.free(c.id_key);
                _ = self.active_calls.swapRemove(i);
                return;
            }
        }
    }

    fn cancelCall(self: *ServerCtx, id_key: []const u8) void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        for (self.active_calls.items) |c| {
            if (std.mem.eql(u8, c.id_key, id_key)) {
                c.slot.cancel(self.io);
                return;
            }
        }
    }

    fn cancelAll(self: *ServerCtx) void {
        self.calls_mu.lockUncancelable(self.io);
        defer self.calls_mu.unlock(self.io);
        for (self.active_calls.items) |c| c.slot.cancel(self.io);
    }
};

fn formatJsonRpcId(allocator: std.mem.Allocator, val: ?std.json.Value) ![]u8 {
    const v = val orelse return try allocator.dupe(u8, "null");
    return switch (v) {
        .integer => |i| try std.fmt.allocPrint(allocator, "{d}", .{i}),
        .string => |s| try std.fmt.allocPrint(allocator, "{f}", .{json_text.Str{ .s = s }}),
        else => try allocator.dupe(u8, "null"),
    };
}

const tools_list_result =
    "{\"tools\":[" ++
    "{\"name\":\"image_to_svg\",\"description\":\"Trace a local raster image (PNG, JPEG, WebP, GIF, BMP) inside the workspace into a validated SVG file using Sushi's Unlimited-SVG model. Writes the SVG to output_path and returns compact metadata (~120 tokens) so large SVGs do not flood context.\",\"inputSchema\":{\"type\":\"object\",\"required\":[\"image_path\",\"output_path\"],\"properties\":{\"image_path\":{\"type\":\"string\",\"description\":\"Path to input raster image inside the workspace root.\"},\"output_path\":{\"type\":\"string\",\"description\":\"Destination .svg file path inside the workspace root (required).\"},\"mode\":{\"type\":\"string\",\"enum\":[\"exact\",\"photo\"],\"default\":\"exact\",\"description\":\"exact (temp=0.0, CAD/UI/icons/charts) or photo (temp=0.6, natural scenes).\"},\"temperature\":{\"type\":\"number\",\"minimum\":0,\"maximum\":2,\"description\":\"Optional explicit sampling temperature override.\"},\"max_tokens\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":32000,\"default\":30000,\"description\":\"Maximum SVG completion tokens.\"},\"model\":{\"type\":\"string\",\"description\":\"Optional model id override.\"},\"return_svg\":{\"type\":\"boolean\",\"default\":false,\"description\":\"Include raw SVG inline in the tool response (hard-capped at 32 KiB).\"}}}}," ++
    "{\"name\":\"list_svg_models\",\"description\":\"List SVG-tracing models available on the connected Sushi server along with load state and resident memory.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}" ++
    "]}";

fn sendResult(ctx: *ServerCtx, id_json: []const u8, result_json: []const u8) void {
    const msg = std.fmt.allocPrint(ctx.allocator, "{{\"jsonrpc\":\"2.0\",\"id\":{s},\"result\":{s}}}", .{ id_json, result_json }) catch return;
    defer ctx.allocator.free(msg);
    ctx.writeLine(msg);
}

fn sendError(ctx: *ServerCtx, id_json: []const u8, code: i32, message: []const u8) void {
    const msg = http.formatJsonRpcError(ctx.allocator, id_json, code, message) catch return;
    defer ctx.allocator.free(msg);
    ctx.writeLine(msg);
}

fn sendToolText(ctx: *ServerCtx, id_json: []const u8, text: []const u8, is_error: bool) void {
    const res = std.fmt.allocPrint(
        ctx.allocator,
        "{{\"content\":[{{\"type\":\"text\",\"text\":{f}}}],\"isError\":{s}}}",
        .{ json_text.Str{ .s = text }, if (is_error) "true" else "false" },
    ) catch return;
    defer ctx.allocator.free(res);
    sendResult(ctx, id_json, res);
}

const WorkerJob = struct {
    ctx: *ServerCtx,
    id_json: []u8,
    raw_line: []u8,

    fn run(job: *WorkerJob) void {
        const ctx = job.ctx;
        const a = ctx.allocator;
        defer {
            a.free(job.id_json);
            a.free(job.raw_line);
            a.destroy(job);
            ctx.workerLeave();
        }
        var cancel_slot: svg_client.CancelSlot = .{};
        ctx.registerCall(job.id_json, &cancel_slot) catch {};
        defer ctx.unregisterCall(job.id_json);

        var parsed = std.json.parseFromSlice(std.json.Value, a, job.raw_line, .{}) catch {
            sendError(ctx, job.id_json, -32700, "Invalid JSON");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(ctx, job.id_json, -32600, "Invalid Request");
            return;
        }
        const params = parsed.value.object.get("params") orelse {
            sendError(ctx, job.id_json, -32602, "Missing params");
            return;
        };
        if (params != .object) {
            sendError(ctx, job.id_json, -32602, "params must be an object");
            return;
        }
        const name_val = params.object.get("name") orelse {
            sendError(ctx, job.id_json, -32602, "Missing tool name");
            return;
        };
        if (name_val != .string) {
            sendError(ctx, job.id_json, -32602, "Tool name must be a string");
            return;
        }
        const args_obj: ?std.json.ObjectMap = if (params.object.get("arguments")) |av| (if (av == .object) av.object else null) else null;

        if (std.mem.eql(u8, name_val.string, "list_svg_models")) {
            handleListSvgModels(ctx, job.id_json, &cancel_slot);
            return;
        }
        if (std.mem.eql(u8, name_val.string, "image_to_svg")) {
            handleImageToSvg(ctx, job.id_json, args_obj, &cancel_slot);
            return;
        }
        sendError(ctx, job.id_json, -32602, "Unknown tool name");
    }
};

fn handleListSvgModels(ctx: *ServerCtx, id_json: []const u8, cancel_slot: *svg_client.CancelSlot) void {
    const a = ctx.allocator;
    const resp = svg_client.request(a, ctx.io, ctx.url, "GET", "/v1/models", null, "application/json", ctx.api_key, &.{}, cancel_slot) catch |err| {
        const msg = std.fmt.allocPrint(a, "Failed to query Sushi server at {s}: {s}", .{ ctx.url, @errorName(err) }) catch return;
        defer a.free(msg);
        sendToolText(ctx, id_json, msg, true);
        return;
    };
    defer resp.deinit(a);
    if (resp.status != 200) {
        sendToolText(ctx, id_json, resp.body, true);
        return;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, a, resp.body, .{}) catch {
        sendToolText(ctx, id_json, "Invalid /v1/models JSON from server", true);
        return;
    };
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.appendSlice(a, "{\"models\":[") catch return;
    var count: usize = 0;
    if (parsed.value == .object) if (parsed.value.object.get("data")) |dv| if (dv == .array) {
        for (dv.array.items) |item| {
            if (item != .object) continue;
            var has_svg = false;
            if (item.object.get("capabilities")) |cv| if (cv == .array) {
                for (cv.array.items) |c| {
                    if (c == .string and std.mem.eql(u8, c.string, "svg_trace")) has_svg = true;
                }
            };
            if (!has_svg) continue;
            const id = if (item.object.get("id")) |v| (if (v == .string) v.string else "") else "";
            const state = if (item.object.get("state")) |v| (if (v == .string) v.string else "unknown") else "unknown";
            const loaded = if (item.object.get("loaded")) |v| (if (v == .bool) v.bool else false) else false;
            const bytes_res: i64 = if (item.object.get("bytes_resident")) |v| (if (v == .integer) v.integer else 0) else 0;
            if (count > 0) out.append(a, ',') catch return;
            out.print(a, "{{\"id\":{f},\"loaded\":{s},\"state\":{f},\"bytes_resident\":{d}}}", .{
                json_text.Str{ .s = id },
                if (loaded) "true" else "false",
                json_text.Str{ .s = state },
                bytes_res,
            }) catch return;
            count += 1;
        }
    };
    out.appendSlice(a, "]}") catch return;
    sendToolText(ctx, id_json, out.items, false);
}

fn handleImageToSvg(ctx: *ServerCtx, id_json: []const u8, args_opt: ?std.json.ObjectMap, cancel_slot: *svg_client.CancelSlot) void {
    const a = ctx.allocator;
    const args = args_opt orelse {
        sendToolText(ctx, id_json, "Missing arguments object (image_path and output_path are required)", true);
        return;
    };
    const img_path_val = args.get("image_path") orelse {
        sendToolText(ctx, id_json, "'image_path' is required", true);
        return;
    };
    const out_path_val = args.get("output_path") orelse {
        sendToolText(ctx, id_json, "'output_path' is required so large SVGs are written to disk instead of flooding context", true);
        return;
    };
    if (img_path_val != .string or out_path_val != .string) {
        sendToolText(ctx, id_json, "'image_path' and 'output_path' must be strings", true);
        return;
    }

    // Enforce workspace confinement on BOTH read and write paths.
    const real_in = switch (repl_tools.confinePath(a, ctx.io, ctx.root, img_path_val.string) catch {
        sendToolText(ctx, id_json, "Failed to resolve image_path", true);
        return;
    }) {
        .ok => |p| p,
        .refused => |msg| {
            sendToolText(ctx, id_json, msg, true);
            return;
        },
    };
    defer a.free(real_in);

    const real_out = switch (repl_tools.confineWriteTarget(a, ctx.io, ctx.root, out_path_val.string) catch {
        sendToolText(ctx, id_json, "Failed to resolve output_path", true);
        return;
    }) {
        .ok => |p| p,
        .refused => |msg| {
            sendToolText(ctx, id_json, msg, true);
            return;
        },
    };
    defer a.free(real_out);

    const img_bytes = blk: {
        var f = std.Io.Dir.openFileAbsolute(ctx.io, real_in, .{}) catch |err| {
            const msg = std.fmt.allocPrint(a, "Cannot open image '{s}': {s}", .{ img_path_val.string, @errorName(err) }) catch return;
            defer a.free(msg);
            sendToolText(ctx, id_json, msg, true);
            return;
        };
        defer f.close(ctx.io);
        var rbuf: [8192]u8 = undefined;
        var r = f.reader(ctx.io, &rbuf);
        break :blk r.interface.allocRemaining(a, .limited(MAX_IMAGE_FILE_BYTES)) catch |err| {
            const msg = std.fmt.allocPrint(a, "Cannot read image '{s}': {s}", .{ img_path_val.string, @errorName(err) }) catch return;
            defer a.free(msg);
            sendToolText(ctx, id_json, msg, true);
            return;
        };
    };
    defer a.free(img_bytes);

    const mode: []const u8 = if (args.get("mode")) |v| blk: {
        if (v != .string) {
            sendToolText(ctx, id_json, "'mode' must be 'exact' or 'photo'", true);
            return;
        }
        if (std.ascii.eqlIgnoreCase(v.string, "exact")) break :blk "exact";
        if (std.ascii.eqlIgnoreCase(v.string, "photo")) break :blk "photo";
        sendToolText(ctx, id_json, "'mode' must be 'exact' or 'photo'", true);
        return;
    } else "exact";
    const return_svg: bool = if (args.get("return_svg")) |v| (if (v == .bool) v.bool else false) else false;
    const max_tokens: u32 = if (args.get("max_tokens")) |v| (if (v == .integer and v.integer > 0) std.math.cast(u32, v.integer) orelse 30000 else 30000) else 30000;

    var path_q: std.ArrayList(u8) = .empty;
    defer path_q.deinit(a);
    path_q.print(a, "/v1/svg/trace?mode={s}&max_tokens={d}", .{ mode, max_tokens }) catch return;
    if (args.get("temperature")) |tv| {
        const tf: ?f64 = switch (tv) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => null,
        };
        if (tf) |t| {
            if (!std.math.isFinite(t) or t < 0.0 or t > 2.0) {
                sendToolText(ctx, id_json, "'temperature' must be between 0.0 and 2.0", true);
                return;
            }
            path_q.print(a, "&temperature={d:.4}", .{t}) catch return;
        }
    }
    if (args.get("model")) |mv| if (mv == .string and mv.string.len > 0) {
        path_q.appendSlice(a, "&model=") catch return;
        svg_client.appendPercentEncoded(a, &path_q, mv.string) catch return;
    };

    const mime = svg_client.sniffImageMime(img_bytes);
    const resp = svg_client.request(a, ctx.io, ctx.url, "POST", path_q.items, mime, "application/json", ctx.api_key, img_bytes, cancel_slot) catch |err| {
        const msg = std.fmt.allocPrint(a, "Sushi server request failed ({s}): {s}", .{ ctx.url, @errorName(err) }) catch return;
        defer a.free(msg);
        sendToolText(ctx, id_json, msg, true);
        return;
    };
    defer resp.deinit(a);
    if (resp.status != 200) {
        sendToolText(ctx, id_json, resp.body, true);
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, a, resp.body, .{}) catch {
        sendToolText(ctx, id_json, "Invalid JSON response from /v1/svg/trace", true);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendToolText(ctx, id_json, "Unexpected response from /v1/svg/trace", true);
        return;
    }
    const obj = parsed.value.object;
    const valid_xml = if (obj.get("valid_xml")) |v| (v == .bool and v.bool) else false;
    const truncated = if (obj.get("truncated")) |v| (v == .bool and v.bool) else false;
    const finish_reason = if (obj.get("finish_reason")) |v| (if (v == .string) v.string else "unknown") else "unknown";
    const svg_str: ?[]const u8 = if (obj.get("svg")) |v| (if (v == .string) v.string else null) else null;

    if (!valid_xml or truncated or svg_str == null) {
        const err_msg = std.fmt.allocPrint(
            a,
            "{{\"valid_xml\":{s},\"truncated\":{s},\"finish_reason\":{f},\"error\":\"SVG trace did not complete valid XML; output_path was not written\"}}",
            .{ if (valid_xml) "true" else "false", if (truncated) "true" else "false", json_text.Str{ .s = finish_reason } },
        ) catch return;
        defer a.free(err_msg);
        sendToolText(ctx, id_json, err_msg, true);
        return;
    }

    const svg = svg_str.?;
    svg_client.writeFileAtomic(a, ctx.io, real_out, svg) catch |err| {
        const msg = std.fmt.allocPrint(a, "Failed to write SVG to '{s}': {s}", .{ out_path_val.string, @errorName(err) }) catch return;
        defer a.free(msg);
        sendToolText(ctx, id_json, msg, true);
        return;
    };

    // Build compact (~120 token) result summary; respect 32 KiB inline cap even when return_svg=true.
    var summary: std.ArrayList(u8) = .empty;
    defer summary.deinit(a);
    summary.print(a, "{{\"output_path\":{f},\"bytes\":{d},\"valid_xml\":true,\"truncated\":false,\"finish_reason\":{f}", .{
        json_text.Str{ .s = out_path_val.string }, svg.len, json_text.Str{ .s = finish_reason },
    }) catch return;
    if (obj.get("viewBox")) |vb| if (vb == .string) {
        summary.print(a, ",\"viewBox\":{f}", .{json_text.Str{ .s = vb.string }}) catch return;
    };
    const ems: i64 = if (obj.get("elapsed_ms")) |v| (if (v == .integer) v.integer else 0) else 0;
    if (obj.get("usage")) |uv| if (uv == .object) {
        const comp: i64 = if (uv.object.get("completion_tokens")) |v| (if (v == .integer) v.integer else 0) else 0;
        summary.print(a, ",\"completion_tokens\":{d},\"elapsed_ms\":{d}", .{ comp, ems }) catch return;
    } else {
        summary.print(a, ",\"elapsed_ms\":{d}", .{ems}) catch return;
    };
    if (obj.get("elements")) |ev| if (ev == .object) {
        const paths: i64 = if (ev.object.get("path")) |v| (if (v == .integer) v.integer else 0) else 0;
        const gs: i64 = if (ev.object.get("g")) |v| (if (v == .integer) v.integer else 0) else 0;
        summary.print(a, ",\"elements\":{{\"path\":{d},\"g\":{d}}}", .{ paths, gs }) catch return;
    };
    if (return_svg) {
        if (svg.len <= MAX_INLINE_SVG_BYTES) {
            summary.print(a, ",\"svg\":{f}", .{json_text.Str{ .s = svg }}) catch return;
        } else {
            summary.appendSlice(a, ",\"inline_omitted_reason\":\"exceeds_32kb_cap\"") catch return;
        }
    }
    summary.append(a, '}') catch return;
    sendToolText(ctx, id_json, summary.items, false);
}

pub fn parseOptions(args: []const []const u8) !McpOptions {
    var opts: McpOptions = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--url") and i + 1 < args.len) {
            i += 1;
            opts.url = args[i];
        } else if (std.mem.eql(u8, a, "--root") and i + 1 < args.len) {
            i += 1;
            opts.root = args[i];
        } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < args.len) {
            i += 1;
            opts.api_key = args[i];
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.HelpRequested;
        } else {
            return error.InvalidArgument;
        }
    }
    return opts;
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const opts = parseOptions(args) catch |err| {
        var ebuf: [2048]u8 = undefined;
        var ew = std.Io.File.stderr().writerStreaming(io, &ebuf);
        ew.interface.writeAll(
            \\Usage: sushi mcp [--url http://127.0.0.1:12345] [--root <workspace_dir>] [--api-key <key>]
            \\
            \\Runs a workspace-confined stdio JSON-RPC 2.0 MCP server exposing `image_to_svg`
            \\and `list_svg_models` backed by a running `sushi serve` instance.
            \\
        ) catch {};
        ew.interface.flush() catch {};
        if (err == error.HelpRequested) return;
        return err;
    };

    const api_key: ?[]const u8 = opts.api_key orelse blk: {
        if (std.c.getenv("SUSHI_API_KEY")) |v| break :blk std.mem.span(v);
        break :blk null;
    };
    const root_raw: []const u8 = opts.root orelse ".";
    const root_real = try std.Io.Dir.realPathFileAlloc(std.Io.Dir.cwd(), io, root_raw, allocator);
    defer allocator.free(root_real);

    var ctx = ServerCtx{
        .allocator = allocator,
        .io = io,
        .url = opts.url,
        .root = root_real,
        .api_key = api_key,
    };
    defer {
        ctx.cancelAll();
        ctx.waitAllWorkers();
        for (ctx.active_calls.items) |c| allocator.free(c.id_key);
        ctx.active_calls.deinit(allocator);
    }

    var rbuf: [65536]u8 = undefined;
    var stdin_r = std.Io.File.stdin().readerStreaming(io, &rbuf);
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);

    while (true) {
        line_buf.clearRetainingCapacity();
        var got_eof = false;
        var oversized = false;
        while (true) {
            const byte = stdin_r.interface.takeByte() catch |err| switch (err) {
                error.EndOfStream => {
                    got_eof = true;
                    break;
                },
                else => return,
            };
            if (byte == '\n') break;
            if (oversized) continue;
            if (byte != '\r') {
                if (line_buf.items.len >= 4 * 1024 * 1024) {
                    oversized = true;
                } else {
                    try line_buf.append(allocator, byte);
                }
            }
        }
        if (oversized) {
            sendError(&ctx, "null", -32600, "Request exceeds 4 MiB line limit");
            continue;
        }
        if (got_eof and line_buf.items.len == 0) break;

        const line = std.mem.trim(u8, line_buf.items, " \t\r\n");
        if (line.len == 0) continue;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch {
            sendError(&ctx, "null", -32700, "Parse error");
            continue;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(&ctx, "null", -32600, "Invalid Request");
            continue;
        }
        const root = parsed.value.object;
        const method_val = root.get("method") orelse continue;
        if (method_val != .string) continue;
        const method = method_val.string;
        const id_val = root.get("id");

        // Notifications (no id or explicit notification)
        if (std.mem.eql(u8, method, "notifications/initialized")) continue;
        if (std.mem.eql(u8, method, "notifications/cancelled")) {
            if (root.get("params")) |pv| if (pv == .object) {
                const rid = formatJsonRpcId(allocator, pv.object.get("requestId")) catch continue;
                defer allocator.free(rid);
                ctx.cancelCall(rid);
            };
            continue;
        }

        const id_json = try formatJsonRpcId(allocator, id_val);
        if (std.mem.eql(u8, method, "initialize")) {
            defer allocator.free(id_json);
            sendResult(
                &ctx,
                id_json,
                "{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"sushi-mcp\",\"version\":\"1.0.0\"}}",
            );
        } else if (std.mem.eql(u8, method, "ping")) {
            defer allocator.free(id_json);
            sendResult(&ctx, id_json, "{}");
        } else if (std.mem.eql(u8, method, "tools/list")) {
            defer allocator.free(id_json);
            sendResult(&ctx, id_json, tools_list_result);
        } else if (std.mem.eql(u8, method, "tools/call")) {
            var id_owned: ?[]u8 = id_json;
            errdefer if (id_owned) |p| allocator.free(p);
            const raw_line = try allocator.dupe(u8, line);
            errdefer allocator.free(raw_line);
            const job = try allocator.create(WorkerJob);
            errdefer allocator.destroy(job);
            job.* = .{
                .ctx = &ctx,
                .id_json = id_owned.?,
                .raw_line = raw_line,
            };
            ctx.workerEnter();
            const t = std.Thread.spawn(.{}, WorkerJob.run, .{job}) catch {
                ctx.workerLeave();
                sendError(&ctx, job.id_json, -32603, "Failed to spawn tool worker thread");
                allocator.free(job.id_json);
                id_owned = null;
                allocator.free(job.raw_line);
                allocator.destroy(job);
                continue;
            };
            id_owned = null;
            t.detach();
        } else {
            defer allocator.free(id_json);
            if (id_val != null) sendError(&ctx, id_json, -32601, "Method not found");
        }
    }
}

test "mcp_stdio: parseOptions parses url, root, and api-key" {
    const argv = [_][]const u8{ "--url", "http://127.0.0.1:9090", "--root", "/tmp", "--api-key", "secret" };
    const opts = try parseOptions(&argv);
    try std.testing.expectEqualStrings("http://127.0.0.1:9090", opts.url);
    try std.testing.expectEqualStrings("/tmp", opts.root.?);
    try std.testing.expectEqualStrings("secret", opts.api_key.?);
}
