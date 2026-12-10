//! Single-page Web UI assembled at comptime from modular sources under `src/webui/`.
//! Zero external bundler, zero extra HTTP requests, zero runtime allocation:
//! `index_html` is baked into the binary as one contiguous `text/html; charset=utf-8` document.

const std = @import("std");

pub const Part = union(enum) {
    file: []const u8,
    text: []const u8,
};

/// Ordered assembly parts. Must stay 1:1 with `src/webui/manifest.json` (enforced by unit tests
/// and `tests/test_webui_parity.cjs` so Zig and Node assemble byte-for-byte identical HTML).
pub const parts = [_]Part{
    .{ .file = "head.html" },
    .{ .text = "<style>\n" },
    .{ .file = "styles.css" },
    .{ .text = "</style>\n</head>\n" },
    .{ .file = "body.html" },
    .{ .text = "<script id=\"dompurify\">\n" },
    .{ .file = "vendor/dompurify.min.js" },
    .{ .text = "</script>\n<script id=\"primitivesScript\">\n" },
    .{ .file = "js/primitives.js" },
    .{ .text = "</script>\n<script>\n" },
    .{ .file = "js/core.js" },
    .{ .text = "\n" },
    .{ .file = "js/markdown.js" },
    .{ .text = "\n" },
    .{ .file = "js/chat.js" },
    .{ .text = "\n" },
    .{ .file = "js/stream.js" },
    .{ .text = "</script>\n<script id=\"modelsScript\">\n" },
    .{ .file = "js/models.js" },
    .{ .text = "</script>\n<script id=\"adminScript\">\n" },
    .{ .file = "js/admin.js" },
    .{ .text = "</script>\n<script id=\"boardScript\">\n" },
    .{ .file = "js/board_settings.js" },
    .{ .text = "\n" },
    .{ .file = "js/board_create.js" },
    .{ .text = "\n" },
    .{ .file = "js/board_workers.js" },
    .{ .text = "\n" },
    .{ .file = "js/board_log.js" },
    .{ .text = "\n" },
    .{ .file = "js/board.js" },
    .{ .text = "</script>\n<script id=\"dashboardScript\">\n\n" },
    .{ .file = "js/dashboard.js" },
    .{ .text = "</script>\n</body>\n</html>\n" },
};

fn assemble() []const u8 {
    comptime {
        var out: []const u8 = "";
        for (parts) |part| {
            const chunk: []const u8 = switch (part) {
                .file => |rel| @embedFile("webui/" ++ rel),
                .text => |s| s,
            };
            out = out ++ chunk;
        }
        return out;
    }
}

/// Complete single-page Web UI HTML served for `/`, `/chat`, `/dashboard`, `/models`, `/settings`, `/downloads`.
pub const index_html: []const u8 = assemble();

const manifest_json = @embedFile("webui/manifest.json");

const ManifestEntry = struct {
    file: ?[]const u8 = null,
    text: ?[]const u8 = null,
};

test "webui: parts table matches webui/manifest.json 1:1" {
    const t = std.testing;
    const parsed = try std.json.parseFromSlice([]const ManifestEntry, t.allocator, manifest_json, .{});
    defer parsed.deinit();

    try t.expectEqual(parts.len, parsed.value.len);
    for (parts, parsed.value) |part, entry| {
        switch (part) {
            .file => |rel| {
                try t.expect(entry.text == null);
                try t.expectEqualStrings(rel, entry.file orelse return error.TestUnexpectedResult);
            },
            .text => |s| {
                try t.expect(entry.file == null);
                try t.expectEqualStrings(s, entry.text orelse return error.TestUnexpectedResult);
            },
        }
    }
}

test "webui: comptime index_html matches disk assembly from manifest.json" {
    const t = std.testing;
    const parsed = try std.json.parseFromSlice([]const ManifestEntry, t.allocator, manifest_json, .{});
    defer parsed.deinit();

    var assembled: std.ArrayList(u8) = .empty;
    defer assembled.deinit(t.allocator);

    const cwd = std.Io.Dir.cwd();
    for (parsed.value) |entry| {
        if (entry.file) |rel| {
            const full_path = try std.fmt.allocPrint(t.allocator, "src/webui/{s}", .{rel});
            defer t.allocator.free(full_path);
            const data = try cwd.readFileAlloc(t.io, full_path, t.allocator, .limited(2 * 1024 * 1024));
            defer t.allocator.free(data);
            try assembled.appendSlice(t.allocator, data);
        } else if (entry.text) |s| {
            try assembled.appendSlice(t.allocator, s);
        } else {
            return error.TestUnexpectedResult;
        }
    }

    try t.expectEqualSlices(u8, index_html, assembled.items);
}

test "webui: assembled page is well-formed and self-contained" {
    const t = std.testing;
    try t.expect(std.mem.startsWith(u8, index_html, "<!DOCTYPE html>\n"));
    try t.expect(std.mem.endsWith(u8, index_html, "</html>\n"));
    try t.expect(index_html.len < 1048576);
    try t.expect(std.mem.indexOf(u8, index_html, "<style>\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "<script id=\"dompurify\">\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "<script id=\"primitivesScript\">\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "</script>\n<script>\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "<script id=\"modelsScript\">\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "<script id=\"adminScript\">\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "<script id=\"boardScript\">\n") != null);
    try t.expect(std.mem.indexOf(u8, index_html, "<script id=\"dashboardScript\">\n") != null);
}
