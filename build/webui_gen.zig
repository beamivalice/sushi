//! Native build-time WebUI assembler and validator (`build/webui_gen.zig`).
//!
//! Invoked by `build.zig` (`addWebuiModule`) as a standalone host build tool:
//!   webui-gen <src/webui dir> <out_dir>
//!
//! Reads `manifest.json`, validates every build-time invariant (manifest completeness,
//! zero orphan files, non-empty `DOMPurify.LICENSE`, `< 1 MiB` size cap, HTML framing,
//! pure-Node script anchors, zero external URLs/CDNs, and static `data-ui` tokens against
//! `UI_KINDS` in `js/primitives.js`), and emits `<out_dir>/index.html` + `<out_dir>/webui_generated.zig`
//! so `src/webui.zig` embeds the assembled document with zero comptime concatenation and zero
//! hand-maintained parts list.

const std = @import("std");

pub const default_max_html_bytes: usize = 1024 * 1024;
const max_part_file_bytes: usize = 2 * 1024 * 1024;
const manifest_filename = "manifest.json";
const vendor_license_filename = "DOMPurify.LICENSE";

const non_embedded_allowlist = [_][]const u8{
    manifest_filename,
    vendor_license_filename,
};

const required_anchors = [_][]const u8{
    "<style>\n",
    "</style>\n</head>\n",
    "<script id=\"dompurify\">\n",
    "<script id=\"primitivesScript\">\n",
    "</script>\n<script>\n",
    "<script id=\"modelsScript\">\n",
    "<script id=\"adminScript\">\n",
    "<script id=\"boardScript\">\n",
    "<script id=\"dashboardScript\">\n",
};

const forbidden_cdn_substrings = [_][]const u8{
    "https://cdn.",
    "http://cdn.",
    "//cdn.",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "unpkg.com",
    "jsdelivr.net",
    "cdnjs.cloudflare.com",
};

pub const ManifestEntry = struct {
    file: ?[]const u8 = null,
    text: ?[]const u8 = null,
};

pub const ValidationError = error{
    InvalidManifest,
    DuplicateManifestFile,
    OrphanFile,
    MissingManifestFile,
    MissingVendorLicense,
    HtmlTooLarge,
    InvalidDocumentFraming,
    MissingRequiredAnchor,
    ExternalResourceForbidden,
    MissingUiKindsRegistry,
    UnknownDataUiToken,
};

pub const GenerateSummary = struct {
    part_files: usize,
    html_bytes: usize,
    data_ui_checked: usize,
};

const generated_zig_source =
    \\//! Generated at build time by build/webui_gen.zig from src/webui/manifest.json.
    \\//! Do not edit by hand; edit files under src/webui/ and rebuild.
    \\
    \\pub const index_html: []const u8 = @embedFile("index.html");
    \\
;

/// Wire the build-time WebUI codegen + validation step into `b` and return a Zig module
/// exposing `pub const index_html: []const u8`.
///
/// Cache invalidation:
/// - Calls `b.dependOnDirectoryContents` on `src/webui` and every non-hidden subdirectory so
///   adding, removing, or renaming ANY file (including orphan files) invalidates configure.
/// - Registers every non-hidden file under `src/webui` via `run.addFileInput` so editing ANY
///   part, `manifest.json`, or `DOMPurify.LICENSE` busts the `Run` cache and re-runs `webui-gen`.
/// - When nothing under `src/webui` changed, both configure and `webui-gen` hit cache (0 ms).
pub fn addWebuiModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
) *std.Build.Module {
    const io = b.graph.io;
    const root_dir = b.root.root_dir.handle;

    var dirs: std.ArrayList([]const u8) = .empty;
    var files: std.ArrayList([]const u8) = .empty;
    collectTreeRecursive(io, b.allocator, root_dir, "src/webui", &dirs, &files) catch |err| {
        std.debug.panic("[webui-gen] failed to scan src/webui: {t}", .{err});
    };
    sortStrings(dirs.items);
    sortStrings(files.items);

    for (dirs.items) |dir_rel| {
        b.dependOnDirectoryContents(b.path(dir_rel));
    }

    const gen_exe = b.addExecutable(.{
        .name = "webui-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("build/webui_gen.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        }),
    });
    const gen_run = b.addRunArtifact(gen_exe);
    gen_run.setName("generate webui bundle");
    gen_run.addDirectoryArg(b.path("src/webui"));
    const out_dir = gen_run.addOutputDirectoryArg("webui_gen");
    for (files.items) |file_rel| {
        gen_run.addFileInput(b.path(file_rel));
    }

    return b.createModule(.{
        .root_source_file = out_dir.path(b, "webui_generated.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const allocator = arena_state.allocator();

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    _ = args.next();
    const src_dir_path = args.next() orelse {
        std.debug.print("usage: webui-gen <src_webui_dir> <out_dir>\n", .{});
        std.process.exit(2);
    };
    const out_dir_path = args.next() orelse {
        std.debug.print("usage: webui-gen <src_webui_dir> <out_dir>\n", .{});
        std.process.exit(2);
    };
    if (args.next() != null) {
        std.debug.print("[webui-gen] error: unexpected extra argument\n", .{});
        std.process.exit(2);
    }

    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(allocator);

    _ = generate(io, allocator, src_dir_path, out_dir_path, default_max_html_bytes, &diag) catch |err| {
        if (diag.items.len > 0) {
            std.debug.print("{s}\n", .{diag.items});
        } else {
            std.debug.print("[webui-gen] error: {t}\n", .{err});
        }
        std.process.exit(1);
    };
}

pub fn generate(
    io: std.Io,
    allocator: std.mem.Allocator,
    src_dir_path: []const u8,
    out_dir_path: []const u8,
    max_html_bytes: usize,
    diag: *std.ArrayList(u8),
) !GenerateSummary {
    var src_dir = std.Io.Dir.cwd().openDir(io, src_dir_path, .{ .iterate = true }) catch |err| {
        try setDiag(allocator, diag, "[webui-gen] error: cannot open '{s}': {t}", .{ src_dir_path, err });
        return err;
    };
    defer src_dir.close(io);

    // 1. Collect every non-hidden file under src_dir_path (sorted POSIX relative paths).
    var disk_dirs: std.ArrayList([]const u8) = .empty;
    defer freeStringList(allocator, &disk_dirs);
    var disk_files: std.ArrayList([]const u8) = .empty;
    defer freeStringList(allocator, &disk_files);
    try collectTreeRecursive(io, allocator, src_dir, "", &disk_dirs, &disk_files);
    sortStrings(disk_files.items);

    // 2. Verify vendor license file exists and is non-empty.
    const license_bytes = src_dir.readFileAlloc(io, vendor_license_filename, allocator, .limited(max_part_file_bytes)) catch |err| {
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: required vendor license '{s}/{s}' is missing ({t})",
            .{ src_dir_path, vendor_license_filename, err },
        );
        return error.MissingVendorLicense;
    };
    defer allocator.free(license_bytes);
    if (std.mem.trim(u8, license_bytes, " \t\r\n").len == 0) {
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: required vendor license '{s}/{s}' is empty",
            .{ src_dir_path, vendor_license_filename },
        );
        return error.MissingVendorLicense;
    }

    // 3. Read and validate manifest.json.
    const manifest_bytes = src_dir.readFileAlloc(io, manifest_filename, allocator, .limited(max_part_file_bytes)) catch |err| {
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: cannot read '{s}/{s}': {t}",
            .{ src_dir_path, manifest_filename, err },
        );
        return error.InvalidManifest;
    };
    defer allocator.free(manifest_bytes);

    const parsed = std.json.parseFromSlice([]const ManifestEntry, allocator, manifest_bytes, .{}) catch |err| {
        try setDiag(allocator, diag, "[webui-gen] error: failed to parse {s}: {t}", .{ manifest_filename, err });
        return error.InvalidManifest;
    };
    defer parsed.deinit();

    if (parsed.value.len == 0) {
        try setDiag(allocator, diag, "[webui-gen] error: {s} must contain at least one entry", .{manifest_filename});
        return error.InvalidManifest;
    }

    var manifest_files: std.ArrayList([]const u8) = .empty;
    defer manifest_files.deinit(allocator);
    var manifest_file_set: std.StringHashMap(void) = .init(allocator);
    defer manifest_file_set.deinit();

    for (parsed.value, 0..) |entry, idx| {
        const has_file = entry.file != null;
        const has_text = entry.text != null;
        if (has_file == has_text) {
            try setDiag(
                allocator,
                diag,
                "[webui-gen] error: {s} entry #{d} must set strictly one of \"file\" or \"text\"",
                .{ manifest_filename, idx },
            );
            return error.InvalidManifest;
        }
        if (entry.file) |rel| {
            if (!isCleanRelativePosixPath(rel)) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: {s} entry #{d} has invalid relative path '{s}'",
                    .{ manifest_filename, idx, rel },
                );
                return error.InvalidManifest;
            }
            if (isNonEmbeddedAllowlisted(rel)) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: {s} must not embed non-embedded file '{s}'",
                    .{ manifest_filename, rel },
                );
                return error.InvalidManifest;
            }
            const gop = try manifest_file_set.getOrPut(rel);
            if (gop.found_existing) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: {s} lists file '{s}' more than once",
                    .{ manifest_filename, rel },
                );
                return error.DuplicateManifestFile;
            }
            try manifest_files.append(allocator, rel);
        }
    }

    // 4. Enforce 1:1 coverage: zero orphan files on disk and zero missing files in manifest.json.
    var disk_file_set: std.StringHashMap(void) = .init(allocator);
    defer disk_file_set.deinit();
    for (disk_files.items) |rel| {
        try disk_file_set.put(rel, {});
        if (isNonEmbeddedAllowlisted(rel)) continue;
        if (!manifest_file_set.contains(rel)) {
            if (std.mem.eql(u8, rel, "index.html")) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: legacy monolithic orphan 'index.html' must not exist under '{s}'",
                    .{src_dir_path},
                );
            } else {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: orphan file '{s}' under '{s}' is not listed in {s} (or non-embedded allowlist)",
                    .{ rel, src_dir_path, manifest_filename },
                );
            }
            return error.OrphanFile;
        }
    }

    for (manifest_files.items) |rel| {
        if (!disk_file_set.contains(rel)) {
            try setDiag(
                allocator,
                diag,
                "[webui-gen] error: {s} references missing file '{s}/{s}'",
                .{ manifest_filename, src_dir_path, rel },
            );
            return error.MissingManifestFile;
        }
    }

    // 5. Assemble exact HTML bytes in manifest order, retaining body.html and js/primitives.js for contract checks.
    var assembled: std.ArrayList(u8) = .empty;
    defer assembled.deinit(allocator);
    try assembled.ensureTotalCapacity(allocator, 512 * 1024);

    var body_html: ?[]u8 = null;
    defer if (body_html) |b| allocator.free(b);
    var primitives_js: ?[]u8 = null;
    defer if (primitives_js) |p| allocator.free(p);

    for (parsed.value) |entry| {
        if (entry.file) |rel| {
            const bytes = src_dir.readFileAlloc(io, rel, allocator, .limited(max_part_file_bytes)) catch |err| {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: cannot read '{s}/{s}': {t}",
                    .{ src_dir_path, rel, err },
                );
                return error.MissingManifestFile;
            };
            if (std.mem.eql(u8, rel, "body.html")) {
                body_html = bytes;
            } else if (std.mem.eql(u8, rel, "js/primitives.js")) {
                primitives_js = bytes;
            } else {
                defer allocator.free(bytes);
                try assembled.appendSlice(allocator, bytes);
                continue;
            }
            try assembled.appendSlice(allocator, bytes);
        } else if (entry.text) |text| {
            try assembled.appendSlice(allocator, text);
        }
    }

    // 6. Validate assembled HTML invariants (size cap, framing, required script anchors, zero external URLs/CDNs).
    try validateAssembledHtml(allocator, assembled.items, max_html_bytes, diag);

    // 7. Validate static `data-ui="..."` tokens in body.html against `UI_KINDS` in js/primitives.js.
    const body_src = body_html orelse {
        try setDiag(allocator, diag, "[webui-gen] error: {s} must include 'body.html'", .{manifest_filename});
        return error.MissingManifestFile;
    };
    const primitives_src = primitives_js orelse {
        try setDiag(allocator, diag, "[webui-gen] error: {s} must include 'js/primitives.js'", .{manifest_filename});
        return error.MissingManifestFile;
    };

    var ui_kinds = try parseUiKinds(allocator, primitives_src, diag);
    defer ui_kinds.deinit(allocator);
    const checked_tokens = try validateDataUiTokens(allocator, body_src, ui_kinds.items, diag);

    // 8. Emit `<out_dir>/index.html` and `<out_dir>/webui_generated.zig`.
    var out_dir = try std.Io.Dir.cwd().createDirPathOpen(io, out_dir_path, .{});
    defer out_dir.close(io);

    try out_dir.writeFile(io, .{ .sub_path = "index.html", .data = assembled.items });
    try out_dir.writeFile(io, .{ .sub_path = "webui_generated.zig", .data = generated_zig_source });

    return .{
        .part_files = manifest_files.items.len,
        .html_bytes = assembled.items.len,
        .data_ui_checked = checked_tokens,
    };
}

pub fn validateAssembledHtml(
    allocator: std.mem.Allocator,
    html: []const u8,
    max_html_bytes: usize,
    diag: *std.ArrayList(u8),
) !void {
    if (html.len >= max_html_bytes) {
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: assembled HTML is {d} bytes (must be < {d} bytes / 1 MiB)",
            .{ html.len, max_html_bytes },
        );
        return error.HtmlTooLarge;
    }

    if (!std.mem.startsWith(u8, html, "<!DOCTYPE html>")) {
        try setDiag(allocator, diag, "[webui-gen] error: assembled HTML must start with '<!DOCTYPE html>'", .{});
        return error.InvalidDocumentFraming;
    }

    const trimmed_end = std.mem.trimEnd(u8, html, " \t\r\n");
    if (!std.mem.endsWith(u8, trimmed_end, "</html>")) {
        try setDiag(allocator, diag, "[webui-gen] error: assembled HTML must end with '</html>'", .{});
        return error.InvalidDocumentFraming;
    }

    for (required_anchors) |anchor| {
        if (std.mem.indexOf(u8, html, anchor) == null) {
            try setDiag(
                allocator,
                diag,
                "[webui-gen] error: assembled HTML is missing required anchor {f}",
                .{std.zig.fmtString(anchor)},
            );
            return error.MissingRequiredAnchor;
        }
    }

    try validateExternalUrls(allocator, html, diag);
}

pub fn validateExternalUrls(
    allocator: std.mem.Allocator,
    html: []const u8,
    diag: *std.ArrayList(u8),
) !void {
    // Scan linearly for forbidden external resource loading or CDN hostnames.
    // Legitimate navigation links (`<a href="https://github.com/...">`), SVG namespace URIs
    // (`http://www.w3.org/2000/svg`), and JS scheme checks (`startsWith("https://")`) are allowed.
    var i: usize = 0;
    while (i < html.len) : (i += 1) {
        const ch = html[i];

        // 1. CSS `@import`
        if (ch == '@' and startsWithIgnoreCase(html[i..], "@import")) {
            if (i + "@import".len == html.len or !isIdentChar(html[i + "@import".len])) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: line {d}: forbidden '@import' in assembled HTML",
                    .{lineNumberAt(html, i)},
                );
                return error.ExternalResourceForbidden;
            }
        }

        // 2. HTML `src="http(s)://..."` or `src='http(s)://...'` or `src="//..."`
        if ((ch == 's' or ch == 'S') and (i == 0 or isAsciiSpace(html[i - 1])) and startsWithIgnoreCase(html[i..], "src=")) {
            const val = skipSpaces(html, i + 4);
            if (quotedExternalUrl(html, val)) |snippet| {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: line {d}: forbidden external resource src={s}",
                    .{ lineNumberAt(html, i), snippet },
                );
                return error.ExternalResourceForbidden;
            }
        }

        // 3. `<link ... href="http(s)://...">` (or single-quoted / protocol-relative)
        if (ch == '<' and startsWithIgnoreCase(html[i..], "<link") and
            i + 5 < html.len and isAsciiSpace(html[i + 5]))
        {
            const tag_end = std.mem.indexOfScalarPos(u8, html, i + 5, '>') orelse html.len;
            const tag = html[i..tag_end];
            if (findAttrExternalUrl(tag, "href=")) |snippet| {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: line {d}: forbidden external <link href={s}>",
                    .{ lineNumberAt(html, i), snippet },
                );
                return error.ExternalResourceForbidden;
            }
        }

        // 4. CSS `url(http(s)://...)` / `url("http(s)://...")` / `url('//...')`
        if ((ch == 'u' or ch == 'U') and (i == 0 or !isIdentChar(html[i - 1])) and startsWithIgnoreCase(html[i..], "url(")) {
            const inner = skipSpaces(html, i + 4);
            if (maybeQuotedExternalUrl(html, inner)) |snippet| {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: line {d}: forbidden external CSS url({s})",
                    .{ lineNumberAt(html, i), snippet },
                );
                return error.ExternalResourceForbidden;
            }
        }

        // 5. JS `fetch("http(s)://...")` / `fetch('http(s)://...')` / `fetch(`http(s)://...`)`
        if ((ch == 'f' or ch == 'F') and (i == 0 or !isIdentChar(html[i - 1])) and startsWithIgnoreCase(html[i..], "fetch(")) {
            const inner = skipSpaces(html, i + 6);
            if (quotedExternalUrl(html, inner)) |snippet| {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: line {d}: forbidden external fetch({s})",
                    .{ lineNumberAt(html, i), snippet },
                );
                return error.ExternalResourceForbidden;
            }
        }

        // 6. Known CDN hostnames anywhere in the bundle.
        for (forbidden_cdn_substrings) |cdn| {
            if (std.ascii.toLower(ch) == cdn[0] and startsWithIgnoreCase(html[i..], cdn)) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: line {d}: forbidden external CDN reference '{s}'",
                    .{ lineNumberAt(html, i), cdn },
                );
                return error.ExternalResourceForbidden;
            }
        }
    }
}

/// Extract registered `data-ui` tokens from `const UI_KINDS = Object.freeze([ ... ]);` in `js/primitives.js`.
pub fn parseUiKinds(
    allocator: std.mem.Allocator,
    primitives_js: []const u8,
    diag: *std.ArrayList(u8),
) !std.ArrayList([]const u8) {
    const marker = "UI_KINDS";
    var search_pos: usize = 0;
    const array_start = while (std.mem.indexOfPos(u8, primitives_js, search_pos, marker)) |pos| {
        const after_name = skipSpaces(primitives_js, pos + marker.len);
        if (after_name < primitives_js.len and primitives_js[after_name] == '=') {
            const rhs = skipSpaces(primitives_js, after_name + 1);
            if (std.mem.startsWith(u8, primitives_js[rhs..], "Object.freeze")) {
                const after_freeze = skipSpaces(primitives_js, rhs + "Object.freeze".len);
                if (after_freeze < primitives_js.len and primitives_js[after_freeze] == '(') {
                    const after_paren = skipSpaces(primitives_js, after_freeze + 1);
                    if (after_paren < primitives_js.len and primitives_js[after_paren] == '[') {
                        break after_paren + 1;
                    }
                }
            }
        }
        search_pos = pos + marker.len;
    } else {
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: js/primitives.js must declare `const UI_KINDS = Object.freeze([...]);`",
            .{},
        );
        return error.MissingUiKindsRegistry;
    };

    var kinds: std.ArrayList([]const u8) = .empty;
    errdefer kinds.deinit(allocator);

    var i = array_start;
    var found_close = false;
    while (i < primitives_js.len) {
        const c = primitives_js[i];
        if (isAsciiSpace(c) or c == ',') {
            i += 1;
            continue;
        }
        if (c == '/' and i + 1 < primitives_js.len and primitives_js[i + 1] == '/') {
            const nl = std.mem.indexOfScalarPos(u8, primitives_js, i + 2, '\n') orelse primitives_js.len;
            i = nl;
            continue;
        }
        if (c == '/' and i + 1 < primitives_js.len and primitives_js[i + 1] == '*') {
            const end = std.mem.indexOfPos(u8, primitives_js, i + 2, "*/") orelse break;
            i = end + 2;
            continue;
        }
        if (c == ']') {
            found_close = true;
            break;
        }
        if (c == '"' or c == '\'') {
            const quote = c;
            const start = i + 1;
            i = start;
            while (i < primitives_js.len and primitives_js[i] != quote) : (i += 1) {
                if (primitives_js[i] == '\\' and i + 1 < primitives_js.len) i += 1;
            }
            if (i >= primitives_js.len) break;
            const token = primitives_js[start..i];
            if (token.len == 0) {
                try setDiag(allocator, diag, "[webui-gen] error: UI_KINDS in js/primitives.js contains an empty token", .{});
                return error.MissingUiKindsRegistry;
            }
            try kinds.append(allocator, token);
            i += 1;
            continue;
        }
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: unexpected token in UI_KINDS at line {d} of js/primitives.js",
            .{lineNumberAt(primitives_js, i)},
        );
        return error.MissingUiKindsRegistry;
    }

    if (!found_close or kinds.items.len == 0) {
        try setDiag(
            allocator,
            diag,
            "[webui-gen] error: UI_KINDS in js/primitives.js is unterminated or empty",
            .{},
        );
        return error.MissingUiKindsRegistry;
    }

    return kinds;
}

/// Verify every static `data-ui="..."` attribute in `body.html` is registered in `ui_kinds`.
pub fn validateDataUiTokens(
    allocator: std.mem.Allocator,
    body_html: []const u8,
    ui_kinds: []const []const u8,
    diag: *std.ArrayList(u8),
) !usize {
    var checked: usize = 0;
    var i: usize = 0;
    while (i < body_html.len) {
        // Skip HTML comments (`<!-- ... -->`).
        if (std.mem.startsWith(u8, body_html[i..], "<!--")) {
            const close = std.mem.indexOfPos(u8, body_html, i + 4, "-->") orelse break;
            i = close + 3;
            continue;
        }

        if (startsWithIgnoreCase(body_html[i..], "data-ui=") and (i == 0 or isAsciiSpace(body_html[i - 1]))) {
            const attr_pos = i;
            var pos = skipSpaces(body_html, i + "data-ui=".len);
            var token: []const u8 = "";
            if (pos < body_html.len and (body_html[pos] == '"' or body_html[pos] == '\'')) {
                const quote = body_html[pos];
                const start = pos + 1;
                const end = std.mem.indexOfScalarPos(u8, body_html, start, quote) orelse {
                    try setDiag(
                        allocator,
                        diag,
                        "[webui-gen] error: body.html:{d}: unterminated data-ui attribute",
                        .{lineNumberAt(body_html, attr_pos)},
                    );
                    return error.UnknownDataUiToken;
                };
                token = body_html[start..end];
                i = end + 1;
            } else {
                const start = pos;
                while (pos < body_html.len and !isAsciiSpace(body_html[pos]) and body_html[pos] != '>') : (pos += 1) {}
                token = body_html[start..pos];
                i = pos;
            }

            if (token.len == 0 or !containsString(ui_kinds, token)) {
                try setDiag(
                    allocator,
                    diag,
                    "[webui-gen] error: body.html:{d}: unknown data-ui=\"{s}\" (not registered in UI_KINDS in js/primitives.js)",
                    .{ lineNumberAt(body_html, attr_pos), token },
                );
                return error.UnknownDataUiToken;
            }
            checked += 1;
            continue;
        }

        i += 1;
    }
    return checked;
}

fn collectTreeRecursive(
    io: std.Io,
    allocator: std.mem.Allocator,
    base_dir: std.Io.Dir,
    rel_dir: []const u8,
    dirs_out: *std.ArrayList([]const u8),
    files_out: *std.ArrayList([]const u8),
) !void {
    if (rel_dir.len > 0) {
        try dirs_out.append(allocator, try allocator.dupe(u8, rel_dir));
    }

    var dir = if (rel_dir.len > 0)
        try base_dir.openDir(io, rel_dir, .{ .iterate = true })
    else
        try base_dir.openDir(io, ".", .{ .iterate = true });
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        const child_rel = if (rel_dir.len > 0)
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_dir, entry.name })
        else
            try allocator.dupe(u8, entry.name);

        switch (entry.kind) {
            .directory => {
                defer allocator.free(child_rel);
                try collectTreeRecursive(io, allocator, base_dir, child_rel, dirs_out, files_out);
            },
            .file, .sym_link => {
                try files_out.append(allocator, child_rel);
            },
            else => allocator.free(child_rel),
        }
    }
}

fn isCleanRelativePosixPath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/' or path[path.len - 1] == '/') return false;
    if (std.mem.indexOfScalar(u8, path, '\\') != null) return false;
    var segs = std.mem.splitScalar(u8, path, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

fn isNonEmbeddedAllowlisted(rel: []const u8) bool {
    return containsString(&non_embedded_allowlist, rel);
}

fn containsString(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn sortStrings(items: [][]const u8) void {
    std.mem.sortUnstable([]const u8, items, {}, struct {
        fn lt(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.lt);
}

fn freeStringList(allocator: std.mem.Allocator, list: *std.ArrayList([]const u8)) void {
    for (list.items) |s| allocator.free(s);
    list.deinit(allocator);
}

fn isAsciiSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

fn skipSpaces(s: []const u8, start: usize) usize {
    var i = start;
    while (i < s.len and isAsciiSpace(s[i])) : (i += 1) {}
    return i;
}

fn startsWithIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (haystack.len < needle.len) return false;
    for (needle, 0..) |nc, idx| {
        if (std.ascii.toLower(haystack[idx]) != std.ascii.toLower(nc)) return false;
    }
    return true;
}

fn hasExternalScheme(s: []const u8) bool {
    return startsWithIgnoreCase(s, "http://") or
        startsWithIgnoreCase(s, "https://") or
        std.mem.startsWith(u8, s, "//");
}

fn quotedExternalUrl(src: []const u8, pos: usize) ?[]const u8 {
    if (pos >= src.len) return null;
    const q = src[pos];
    if (q != '"' and q != '\'' and q != '`') return null;
    const inner = src[pos + 1 ..];
    if (!hasExternalScheme(inner)) return null;
    const end_rel = std.mem.indexOfScalar(u8, inner, q) orelse @min(inner.len, 48);
    return src[pos .. pos + 1 + @min(end_rel, 48) + @intFromBool(end_rel < inner.len)];
}

fn maybeQuotedExternalUrl(src: []const u8, pos: usize) ?[]const u8 {
    if (pos >= src.len) return null;
    if (src[pos] == '"' or src[pos] == '\'') return quotedExternalUrl(src, pos);
    if (!hasExternalScheme(src[pos..])) return null;
    const rest = src[pos..];
    const close = std.mem.indexOfScalar(u8, rest, ')') orelse @min(rest.len, 48);
    return rest[0..@min(close, 48)];
}

fn findAttrExternalUrl(tag: []const u8, attr: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i + attr.len < tag.len) : (i += 1) {
        if ((i == 0 or isAsciiSpace(tag[i - 1])) and startsWithIgnoreCase(tag[i..], attr)) {
            const val_pos = skipSpaces(tag, i + attr.len);
            if (quotedExternalUrl(tag, val_pos)) |snippet| return snippet;
        }
    }
    return null;
}

fn lineNumberAt(src: []const u8, offset: usize) usize {
    return 1 + std.mem.count(u8, src[0..@min(offset, src.len)], "\n");
}

fn setDiag(
    allocator: std.mem.Allocator,
    diag: *std.ArrayList(u8),
    comptime fmt: []const u8,
    args: anytype,
) !void {
    diag.clearRetainingCapacity();
    const msg = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(msg);
    try diag.appendSlice(allocator, msg);
}

// ============================================================================
// Unit Tests (`zig test build/webui_gen.zig` & `zig test build.zig`)
// ============================================================================

const TestFixture = struct {
    tmp: std.testing.TmpDir,
    src_path: []u8,
    out_path: []u8,

    fn init(allocator: std.mem.Allocator) !TestFixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const io = std.testing.io;

        try tmp.dir.createDirPath(io, "src/js");
        try tmp.dir.createDirPath(io, "src/vendor");

        const manifest =
            \\[
            \\  { "file": "head.html" },
            \\  { "text": "<style>\n" },
            \\  { "file": "styles.css" },
            \\  { "text": "</style>\n</head>\n" },
            \\  { "file": "body.html" },
            \\  { "text": "<script id=\"dompurify\">\n" },
            \\  { "file": "vendor/dompurify.min.js" },
            \\  { "text": "</script>\n<script id=\"primitivesScript\">\n" },
            \\  { "file": "js/primitives.js" },
            \\  { "text": "</script>\n<script>\n" },
            \\  { "file": "js/core.js" },
            \\  { "text": "</script>\n<script id=\"modelsScript\">\n" },
            \\  { "file": "js/models.js" },
            \\  { "text": "</script>\n<script id=\"adminScript\">\n" },
            \\  { "file": "js/admin.js" },
            \\  { "text": "</script>\n<script id=\"boardScript\">\n" },
            \\  { "file": "js/board.js" },
            \\  { "text": "</script>\n<script id=\"dashboardScript\">\n" },
            \\  { "file": "js/dashboard.js" },
            \\  { "text": "</script>\n</body>\n</html>\n" }
            \\]
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "src/manifest.json", .data = manifest });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/DOMPurify.LICENSE", .data = "Apache-2.0 OR MPL-2.0\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/head.html", .data = "<!DOCTYPE html>\n<html>\n<head>\n<title>sushi</title>\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/styles.css", .data = "body { color: #111; }\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "src/body.html",
            .data = "<body>\n<a href=\"https://github.com/beamivalice/sushi\">sushi</a>\n<span data-ui=\"status-pill\">ok</span>\n<!-- <div data-ui=\"commented-out\"></div> -->\n",
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/vendor/dompurify.min.js", .data = "window.DOMPurify={};\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/js/primitives.js", .data =
            \\const SVG_NS = "http://www.w3.org/2000/svg";
            \\const UI_KINDS = Object.freeze([
            \\  "banner",
            \\  "status-pill",
            \\]);
            \\window.SushiUI = { UI_KINDS };
            \\
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/js/core.js", .data = "const core = 1;\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/js/models.js", .data = "const models = 1;\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/js/admin.js", .data = "const admin = 1;\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/js/board.js", .data = "const board = 1;\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/js/dashboard.js", .data = "const dash = 1;\n" });

        const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
        defer allocator.free(root);
        const src_path = try std.fmt.allocPrint(allocator, "{s}/src", .{root});
        errdefer allocator.free(src_path);
        const out_path = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
        return .{ .tmp = tmp, .src_path = src_path, .out_path = out_path };
    }

    fn deinit(self: *TestFixture, allocator: std.mem.Allocator) void {
        allocator.free(self.src_path);
        allocator.free(self.out_path);
        self.tmp.cleanup();
    }
};

test "webui_gen: valid fixture passes and emits byte-exact index.html + webui_generated.zig" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    // Hidden files (e.g. macOS .DS_Store) must be ignored cleanly.
    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/.DS_Store", .data = "finder-meta" });

    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    const summary = try generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag);
    try t.expectEqual(@as(usize, 10), summary.part_files);
    try t.expectEqual(@as(usize, 1), summary.data_ui_checked);
    try t.expect(summary.html_bytes > 0);

    const emitted_html = try fx.tmp.dir.readFileAlloc(t.io, "out/index.html", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(emitted_html);
    try t.expectEqual(summary.html_bytes, emitted_html.len);
    try t.expect(std.mem.startsWith(u8, emitted_html, "<!DOCTYPE html>\n"));
    try t.expect(std.mem.endsWith(u8, emitted_html, "</html>\n"));

    const emitted_zig = try fx.tmp.dir.readFileAlloc(t.io, "out/webui_generated.zig", t.allocator, .limited(4096));
    defer t.allocator.free(emitted_zig);
    try t.expect(std.mem.indexOf(u8, emitted_zig, "@embedFile(\"index.html\")") != null);
}

test "webui_gen: rejects orphan files and legacy index.html" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/js/orphan.js", .data = "console.log(1);\n" });
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    try t.expectError(error.OrphanFile, generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag));
    try t.expect(std.mem.indexOf(u8, diag.items, "js/orphan.js") != null);
}

test "webui_gen: rejects missing or empty DOMPurify.LICENSE" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/DOMPurify.LICENSE", .data = "   \n\t " });
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    try t.expectError(error.MissingVendorLicense, generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag));

    try fx.tmp.dir.deleteFile(t.io, "src/DOMPurify.LICENSE");
    try t.expectError(error.MissingVendorLicense, generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag));
}

test "webui_gen: rejects assembled HTML at or over size cap" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    try t.expectError(error.HtmlTooLarge, generate(t.io, t.allocator, fx.src_path, fx.out_path, 128, &diag));
    try t.expect(std.mem.indexOf(u8, diag.items, "must be < 128 bytes") != null);
}

test "webui_gen: rejects missing DOCTYPE or missing closing html tag" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/head.html", .data = "<html>\n<head>\n" });
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    try t.expectError(error.InvalidDocumentFraming, generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag));
    try t.expect(std.mem.indexOf(u8, diag.items, "<!DOCTYPE html>") != null);
}

test "webui_gen: rejects missing required script anchor" {
    const t = std.testing;
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);

    const broken =
        "<!DOCTYPE html>\n<style>\n</style>\n</head>\n" ++
        "<script id=\"dompurify\">\n</script>\n<script>\n" ++
        "<script id=\"modelsScript\">\n<script id=\"adminScript\">\n" ++
        "<script id=\"boardScript\">\n<script id=\"dashboardScript\">\n</html>\n";
    try t.expectError(error.MissingRequiredAnchor, validateAssembledHtml(t.allocator, broken, default_max_html_bytes, &diag));
    try t.expect(std.mem.indexOf(u8, diag.items, "primitivesScript") != null);
}

test "webui_gen: rejects external URLs and CDNs while allowing github links and SVG_NS" {
    const t = std.testing;
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);

    const safe =
        "<a href=\"https://github.com/beamivalice/sushi\">repo</a>\n" ++
        "const SVG_NS = \"http://www.w3.org/2000/svg\";\n" ++
        "const ok = text.startsWith(\"https://\");\n";
    try validateExternalUrls(t.allocator, safe, &diag);

    const bad_cases = [_][]const u8{
        "<script src=\"https://example.com/a.js\"></script>",
        "<link rel=\"stylesheet\" href=\"https://example.com/a.css\">",
        "body { background: url(https://example.com/bg.png); }",
        "body { background: url('http://example.com/bg.png'); }",
        "@import \"other.css\";",
        "fetch(\"https://api.example.com/data\")",
        "const x = \"https://cdn.example.com/lib.js\";",
        "const f = \"https://fonts.googleapis.com/css2\";",
    };
    for (bad_cases) |bad| {
        try t.expectError(error.ExternalResourceForbidden, validateExternalUrls(t.allocator, bad, &diag));
    }
}

test "webui_gen: rejects unknown data-ui token in body.html with line number" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    try fx.tmp.dir.writeFile(t.io, .{
        .sub_path = "src/body.html",
        .data = "<body>\n<span data-ui=\"status-pill\">ok</span>\n<span data-ui=\"stauts-pill\">typo</span>\n",
    });
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    try t.expectError(error.UnknownDataUiToken, generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag));
    try t.expect(std.mem.indexOf(u8, diag.items, "body.html:3") != null);
    try t.expect(std.mem.indexOf(u8, diag.items, "stauts-pill") != null);
}
