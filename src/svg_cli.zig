//! `sushi svg`: Human CLI for tracing raster images into validated SVGs via a running
//! `sushi serve` instance (`POST /v1/svg/trace`).
const std = @import("std");
const svg_client = @import("svg_http_client.zig");

pub const CliOptions = struct {
    image_path: []const u8 = "",
    output_path: ?[]const u8 = null,
    mode: []const u8 = "exact",
    temperature: ?f32 = null,
    max_tokens: u32 = 30000,
    url: []const u8 = "http://127.0.0.1:12345",
    api_key: ?[]const u8 = null,
    model: ?[]const u8 = null,
    allow_partial: bool = false,
};

pub fn parseArgs(args: []const []const u8) !CliOptions {
    var opts: CliOptions = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if ((std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--output")) and i + 1 < args.len) {
            i += 1;
            opts.output_path = args[i];
        } else if (std.mem.eql(u8, a, "--mode") and i + 1 < args.len) {
            i += 1;
            if (!std.ascii.eqlIgnoreCase(args[i], "exact") and !std.ascii.eqlIgnoreCase(args[i], "photo")) {
                return error.InvalidArgument;
            }
            opts.mode = if (std.ascii.eqlIgnoreCase(args[i], "photo")) "photo" else "exact";
        } else if ((std.mem.eql(u8, a, "--temp") or std.mem.eql(u8, a, "--temperature")) and i + 1 < args.len) {
            i += 1;
            opts.temperature = std.fmt.parseFloat(f32, args[i]) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            opts.max_tokens = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--url") and i + 1 < args.len) {
            i += 1;
            opts.url = args[i];
        } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < args.len) {
            i += 1;
            opts.api_key = args[i];
        } else if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            opts.model = args[i];
        } else if (std.mem.eql(u8, a, "--allow-partial")) {
            opts.allow_partial = true;
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.HelpRequested;
        } else if (a.len > 0 and a[0] != '-' and opts.image_path.len == 0) {
            opts.image_path = a;
        } else {
            return error.InvalidArgument;
        }
    }
    if (opts.image_path.len == 0) return error.HelpRequested;
    return opts;
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var ebuf: [4096]u8 = undefined;
    var ew = std.Io.File.stderr().writerStreaming(io, &ebuf);

    const opts = parseArgs(args) catch |err| {
        ew.interface.writeAll(
            \\Usage: sushi svg <image_path> [-o out.svg] [--mode exact|photo] [--temp <f>]
            \\                 [--max-tokens 30000] [--url http://127.0.0.1:12345] [--model <id>]
            \\
            \\Traces a raster image (PNG, JPEG, WebP, GIF, BMP) into a validated SVG via `sushi serve`.
            \\Use `-o -` (or omit `-o`) to print the SVG to stdout.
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

    const img_bytes = blk: {
        var f = std.Io.Dir.cwd().openFile(io, opts.image_path, .{}) catch |err| {
            ew.interface.print("sushi svg: cannot open '{s}': {s}\n", .{ opts.image_path, @errorName(err) }) catch {};
            ew.interface.flush() catch {};
            return err;
        };
        defer f.close(io);
        var rbuf: [8192]u8 = undefined;
        var r = f.reader(io, &rbuf);
        break :blk try r.interface.allocRemaining(allocator, .limited(64 * 1024 * 1024));
    };
    defer allocator.free(img_bytes);

    var path_q: std.ArrayList(u8) = .empty;
    defer path_q.deinit(allocator);
    try path_q.print(allocator, "/v1/svg/trace?mode={s}&max_tokens={d}", .{ opts.mode, opts.max_tokens });
    if (opts.temperature) |t| try path_q.print(allocator, "&temperature={d:.4}", .{t});
    if (opts.model) |m| {
        try path_q.appendSlice(allocator, "&model=");
        try svg_client.appendPercentEncoded(allocator, &path_q, m);
    }
    if (opts.allow_partial) try path_q.appendSlice(allocator, "&allow_partial=1");

    const mime = svg_client.sniffImageMime(img_bytes);
    const resp = svg_client.request(allocator, io, opts.url, "POST", path_q.items, mime, "application/json", api_key, img_bytes, null) catch |err| {
        ew.interface.print("sushi svg: failed to reach {s}: {s}\nHint: start `sushi serve --model /path/to/Unlimited-SVG` first.\n", .{ opts.url, @errorName(err) }) catch {};
        ew.interface.flush() catch {};
        return err;
    };
    defer resp.deinit(allocator);

    if (resp.status != 200) {
        ew.interface.print("sushi svg: server returned HTTP {d}: {s}\n", .{ resp.status, resp.body }) catch {};
        ew.interface.flush() catch {};
        return error.SvgTraceFailed;
    }

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, resp.body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadHttpResponse;
    const obj = parsed.value.object;
    const svg_str: ?[]const u8 = if (obj.get("svg")) |v| (if (v == .string) v.string else null) else null;
    if (svg_str == null) {
        ew.interface.print("sushi svg: SVG output was truncated or invalid XML (pass --allow-partial to inspect).\n", .{}) catch {};
        ew.interface.flush() catch {};
        return error.SvgValidationFailed;
    }
    const svg = svg_str.?;

    if (opts.output_path) |out_p| {
        if (std.mem.eql(u8, out_p, "-")) {
            var obuf: [8192]u8 = undefined;
            var ow = std.Io.File.stdout().writerStreaming(io, &obuf);
            try ow.interface.writeAll(svg);
            try ow.interface.writeByte('\n');
            try ow.interface.flush();
        } else {
            const abs_out = if (std.fs.path.isAbsolute(out_p))
                try allocator.dupe(u8, out_p)
            else blk: {
                const cwd = try std.Io.Dir.realPathFileAlloc(std.Io.Dir.cwd(), io, ".", allocator);
                defer allocator.free(cwd);
                break :blk try std.fs.path.join(allocator, &.{ cwd, out_p });
            };
            defer allocator.free(abs_out);
            try svg_client.writeFileAtomic(allocator, io, abs_out, svg);
            var comp: i64 = 0;
            var ems: i64 = 0;
            if (obj.get("elapsed_ms")) |v| if (v == .integer) {
                ems = v.integer;
            };
            if (obj.get("usage")) |uv| if (uv == .object) {
                if (uv.object.get("completion_tokens")) |v| if (v == .integer) {
                    comp = v.integer;
                };
            };
            ew.interface.print("Wrote {s} ({d} bytes, {d} tokens, {d} ms)\n", .{ out_p, svg.len, comp, ems }) catch {};
            ew.interface.flush() catch {};
        }
    } else {
        var obuf: [8192]u8 = undefined;
        var ow = std.Io.File.stdout().writerStreaming(io, &obuf);
        try ow.interface.writeAll(svg);
        try ow.interface.writeByte('\n');
        try ow.interface.flush();
    }
}

test "svg_cli: parseArgs handles flags and positional image" {
    const argv = [_][]const u8{ "diagram.png", "-o", "diagram.svg", "--mode", "photo", "--temp", "0.5", "--max-tokens", "12000" };
    const opts = try parseArgs(&argv);
    try std.testing.expectEqualStrings("diagram.png", opts.image_path);
    try std.testing.expectEqualStrings("diagram.svg", opts.output_path.?);
    try std.testing.expectEqualStrings("photo", opts.mode);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), opts.temperature.?, 1e-6);
    try std.testing.expectEqual(@as(u32, 12000), opts.max_tokens);
}
