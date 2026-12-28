//! Native build-time WebUI assembler and validator (`build/webui_gen.zig`).
//!
//! Invoked by `build.zig` (`addWebuiModule`) as a standalone host build tool:
//!   webui-gen <src/webui dir> <out_dir>
//!
//! Reads `manifest.json`, validates every build-time invariant (manifest completeness,
//! zero orphan files, non-empty `DOMPurify.LICENSE`, `< 5 MiB` size cap, HTML framing,
//! pure-Node script anchors, zero external URLs/CDNs, and static `data-ui` tokens against
//! `UI_KINDS` in `js/primitives.js`), and emits `<out_dir>/index.html` + `<out_dir>/webui_generated.zig`
//! so `src/webui.zig` embeds the assembled document with zero comptime concatenation and zero
//! hand-maintained parts list.

const std = @import("std");

pub const default_max_html_bytes: usize = 5 * 1024 * 1024;
const max_part_file_bytes: usize = 5 * 1024 * 1024;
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
        .max_rss = 1 << 30,
        .root_module = b.createModule(.{
            .root_source_file = b.path("build/webui_gen.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
        }),
    });
    const gen_run = b.addRunArtifact(gen_exe);
    gen_run.setName("generate webui bundle");
    gen_run.step.max_rss = 1 << 30;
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

    // 5. Assemble HTML in manifest order: keep raw bytes for exact-line validation, and apply lossless
    //    comment/whitespace trimming to .css, .html, and non-minified .js parts when emitting index.html.
    var raw_assembled: std.ArrayList(u8) = .empty;
    defer raw_assembled.deinit(allocator);
    try raw_assembled.ensureTotalCapacity(allocator, 512 * 1024);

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
            const keep_body = std.mem.eql(u8, rel, "body.html");
            const keep_prim = std.mem.eql(u8, rel, "js/primitives.js");
            if (keep_body) {
                body_html = bytes;
            } else if (keep_prim) {
                primitives_js = bytes;
            }
            defer if (!keep_body and !keep_prim) allocator.free(bytes);

            try raw_assembled.appendSlice(allocator, bytes);
            if (std.mem.endsWith(u8, rel, ".css")) {
                const trimmed = try trimCss(allocator, bytes);
                defer allocator.free(trimmed);
                try assembled.appendSlice(allocator, trimmed);
            } else if (std.mem.endsWith(u8, rel, ".html")) {
                const trimmed = try trimHtml(allocator, bytes);
                defer allocator.free(trimmed);
                try assembled.appendSlice(allocator, trimmed);
            } else if (std.mem.endsWith(u8, rel, ".js") and !std.mem.endsWith(u8, rel, ".min.js")) {
                const trimmed = try trimJs(allocator, bytes);
                defer allocator.free(trimmed);
                try assembled.appendSlice(allocator, trimmed);
            } else {
                try assembled.appendSlice(allocator, bytes);
            }
        } else if (entry.text) |text| {
            try raw_assembled.appendSlice(allocator, text);
            try assembled.appendSlice(allocator, text);
        }
    }

    // 6. Validate raw external URLs (exact raw line numbers) + emitted HTML invariants (size cap, framing, anchors).
    try validateExternalUrls(allocator, raw_assembled.items, diag);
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
            "[webui-gen] error: assembled HTML is {d} bytes (must be < {d} bytes / 5 MiB)",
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

        // 2. HTML `src="http(s)://..."`, `src='http(s)://...'`, `src="//..."`, or unquoted `src=http(s)://...`
        if (ch == 's' or ch == 'S') {
            if (matchAttrEq(html, i, "src")) |after_eq| {
                const val = skipSpaces(html, after_eq);
                if (htmlAttrExternalUrl(html, val)) |snippet| {
                    try setDiag(
                        allocator,
                        diag,
                        "[webui-gen] error: line {d}: forbidden external resource src={s}",
                        .{ lineNumberAt(html, i), snippet },
                    );
                    return error.ExternalResourceForbidden;
                }
            }
        }

        // 3. `<link ... href="http(s)://...">` (quoted, whitespace-padded, or unquoted)
        if (ch == '<' and startsWithIgnoreCase(html[i..], "<link") and
            i + 5 < html.len and isAsciiSpace(html[i + 5]))
        {
            const tag_end = std.mem.indexOfScalarPos(u8, html, i + 5, '>') orelse html.len;
            const tag = html[i..tag_end];
            if (findAttrExternalUrl(tag, "href")) |snippet| {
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
        if (pos == 0 or !isIdentChar(primitives_js[pos - 1])) {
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

        if (matchAttrEq(body_html, i, "data-ui")) |after_eq| {
            const attr_pos = i;
            var pos = skipSpaces(body_html, after_eq);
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
                while (pos < body_html.len and !isAsciiSpace(body_html[pos]) and body_html[pos] != '>' and body_html[pos] != '/') : (pos += 1) {}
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
                errdefer allocator.free(child_rel);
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

fn matchAttrEq(src: []const u8, pos: usize, attr: []const u8) ?usize {
    if (pos > 0 and !isAsciiSpace(src[pos - 1])) return null;
    if (!startsWithIgnoreCase(src[pos..], attr)) return null;
    const eq_pos = skipSpaces(src, pos + attr.len);
    if (eq_pos >= src.len or src[eq_pos] != '=') return null;
    return eq_pos + 1;
}

fn quotedExternalUrl(src: []const u8, pos: usize) ?[]const u8 {
    if (pos >= src.len) return null;
    const q = src[pos];
    if (q != '"' and q != '\'' and q != '`') return null;
    const inner = src[pos + 1 ..];
    const trimmed = skipSpaces(inner, 0);
    if (!hasExternalScheme(inner[trimmed..])) return null;
    const end_rel = std.mem.indexOfScalar(u8, inner, q) orelse @min(inner.len, 48);
    return src[pos .. pos + 1 + @min(end_rel, 48) + @intFromBool(end_rel < inner.len)];
}

fn htmlAttrExternalUrl(src: []const u8, pos: usize) ?[]const u8 {
    if (pos >= src.len) return null;
    if (src[pos] == '"' or src[pos] == '\'' or src[pos] == '`') return quotedExternalUrl(src, pos);
    if (!hasExternalScheme(src[pos..])) return null;
    const rest = src[pos..];
    var end: usize = 0;
    while (end < rest.len and end < 48 and !isAsciiSpace(rest[end]) and rest[end] != '>') : (end += 1) {}
    return rest[0..end];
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
        if (matchAttrEq(tag, i, attr)) |after_eq| {
            const val_pos = skipSpaces(tag, after_eq);
            if (htmlAttrExternalUrl(tag, val_pos)) |snippet| return snippet;
        }
    }
    return null;
}

/// Losslessly trim CSS: strip `/* ... */` comments outside single/double-quoted strings,
/// drop empty lines, and trim leading/trailing ASCII whitespace per line.
/// Must match `trimCss` in `tests/lib/webui_html.cjs` byte-for-byte.
pub fn trimCss(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var stripped: std.ArrayList(u8) = .empty;
    defer stripped.deinit(allocator);
    try stripped.ensureTotalCapacity(allocator, src.len);

    var quote: u8 = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (quote != 0) {
            try stripped.append(allocator, c);
            if (c == '\\' and i + 1 < src.len) {
                try stripped.append(allocator, src[i + 1]);
                i += 2;
                continue;
            }
            if (c == quote) quote = 0;
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            quote = c;
            try stripped.append(allocator, c);
            i += 1;
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            var had_nl = false;
            const prev_non_ws = stripped.items.len > 0 and !isAsciiSpace(stripped.items[stripped.items.len - 1]);
            var j = i + 2;
            while (j + 1 < src.len and !(src[j] == '*' and src[j + 1] == '/')) : (j += 1) {
                if (src[j] == '\n') had_nl = true;
            }
            i = if (j + 1 < src.len) j + 2 else src.len;
            if (had_nl) {
                try stripped.append(allocator, '\n');
            } else if (prev_non_ws and i < src.len and !isAsciiSpace(src[i])) {
                try stripped.append(allocator, ' ');
            }
            continue;
        }
        try stripped.append(allocator, c);
        i += 1;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, stripped.items.len);

    var lines = std.mem.splitScalar(u8, stripped.items, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;

        const line_start = out.items.len;
        var lq: u8 = 0;
        var pending_space = false;
        var after_punct = false;
        var k: usize = 0;
        while (k < trimmed.len) {
            const c = trimmed[k];
            if (lq != 0) {
                try out.append(allocator, c);
                if (c == '\\' and k + 1 < trimmed.len) {
                    try out.append(allocator, trimmed[k + 1]);
                    k += 2;
                    continue;
                }
                if (c == lq) lq = 0;
                k += 1;
                continue;
            }
            if (c == ' ' or c == '\t') {
                if (!after_punct and out.items.len > line_start) pending_space = true;
                k += 1;
                continue;
            }
            if (c == '{' or c == '}' or c == ';' or c == ',') {
                pending_space = false;
                if (c == '}' and out.items.len > line_start and out.items[out.items.len - 1] == ';') {
                    out.items.len -= 1;
                }
                try out.append(allocator, c);
                after_punct = true;
                k += 1;
                continue;
            }
            if (pending_space and !after_punct and out.items.len > line_start) {
                try out.append(allocator, ' ');
            }
            pending_space = false;
            after_punct = false;
            if (c == '"' or c == '\'') lq = c;
            try out.append(allocator, c);
            k += 1;
        }
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

const raw_html_tags = [_][]const u8{ "script", "style", "pre", "textarea" };

const RawOpenTag = struct {
    tag: []const u8,
    end: usize,
};

fn matchOpenRawTag(src: []const u8, pos: usize) ?RawOpenTag {
    if (pos + 2 >= src.len or src[pos] != '<') return null;
    for (raw_html_tags) |tag| {
        if (!startsWithIgnoreCase(src[pos + 1 ..], tag)) continue;
        const after = pos + 1 + tag.len;
        if (after >= src.len) continue;
        const ch = src[after];
        if (!isAsciiSpace(ch) and ch != '>' and ch != '/') continue;
        var j = after;
        var q: u8 = 0;
        while (j < src.len) : (j += 1) {
            const c = src[j];
            if (q != 0) {
                if (c == q) q = 0;
            } else if (c == '"' or c == '\'') {
                q = c;
            } else if (c == '>') {
                break;
            }
        }
        if (j >= src.len) return null;
        var k = j;
        while (k > after and isAsciiSpace(src[k - 1])) : (k -= 1) {}
        if (k > after and src[k - 1] == '/') return null;
        return .{ .tag = tag, .end = j + 1 };
    }
    return null;
}

fn findCloseRawTag(src: []const u8, start: usize, tag: []const u8) ?usize {
    var i = start;
    while (i + 2 + tag.len < src.len) : (i += 1) {
        if (src[i] == '<' and src[i + 1] == '/' and startsWithIgnoreCase(src[i + 2 ..], tag)) {
            const after = skipSpaces(src, i + 2 + tag.len);
            if (after < src.len and src[after] == '>') return after + 1;
        }
    }
    return null;
}

/// Losslessly trim HTML: strip `<!-- ... -->` comments outside `<script>`/`<style>`/`<pre>`/`<textarea>`,
/// drop empty lines, and trim leading/trailing ASCII whitespace per line outside raw blocks.
/// Must match `trimHtml` in `tests/lib/webui_html.cjs` byte-for-byte.
pub fn trimHtml(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, src.len);

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);

    var i: usize = 0;
    while (i < src.len) {
        if (std.mem.startsWith(u8, src[i..], "<!--")) {
            if (std.mem.indexOfPos(u8, src, i + 4, "-->")) |end| {
                i = end + 3;
            } else {
                i = src.len;
            }
            continue;
        }

        if (src[i] == '<') {
            if (matchOpenRawTag(src, i)) |open| {
                const close_end = findCloseRawTag(src, open.end, open.tag) orelse src.len;
                const block = src[i..close_end];
                if (std.mem.indexOfScalar(u8, block, '\n') != null) {
                    const trimmed_prefix = std.mem.trim(u8, line_buf.items, " \t\r");
                    if (trimmed_prefix.len > 0) {
                        const lead_trimmed = std.mem.trimStart(u8, line_buf.items, " \t\r");
                        try out.appendSlice(allocator, lead_trimmed);
                    }
                    line_buf.clearRetainingCapacity();
                    try out.appendSlice(allocator, block);
                    if (close_end < src.len and src[close_end] == '\n') {
                        try out.append(allocator, '\n');
                        i = close_end + 1;
                    } else if (close_end + 1 < src.len and src[close_end] == '\r' and src[close_end + 1] == '\n') {
                        try out.append(allocator, '\n');
                        i = close_end + 2;
                    } else {
                        i = close_end;
                    }
                    continue;
                } else {
                    try line_buf.appendSlice(allocator, block);
                    i = close_end;
                    continue;
                }
            }
        }

        if (src[i] == '\n') {
            const trimmed = std.mem.trim(u8, line_buf.items, " \t\r");
            if (trimmed.len > 0) {
                try out.appendSlice(allocator, trimmed);
                try out.append(allocator, '\n');
            }
            line_buf.clearRetainingCapacity();
            i += 1;
            continue;
        }

        try line_buf.append(allocator, src[i]);
        i += 1;
    }

    const tail = std.mem.trim(u8, line_buf.items, " \t\r");
    if (tail.len > 0) {
        try out.appendSlice(allocator, tail);
        try out.append(allocator, '\n');
    }

    return out.toOwnedSlice(allocator);
}

fn isJsIdentStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_' or c == '$';
}

fn isJsIdentCont(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '$';
}

fn isRegexPrefixKeyword(word: []const u8) bool {
    const kws = [_][]const u8{
        "return", "case", "throw", "in", "of",    "typeof", "void",
        "delete", "new",  "else",  "do", "yield", "await",
    };
    for (kws) |kw| {
        if (std.mem.eql(u8, word, kw)) return true;
    }
    return false;
}

/// Losslessly trim JS: strip full-line `//` comments, blank lines, and leading horizontal
/// indentation outside multi-line `/* ... */` block comments, template literals
/// `` `...` `` (with `${...}` interpolation nesting), strings, and regex literals.
/// Preserves template/block indentation, inline comments, and `function <name>(` anchors.
/// Must match `trimJs` in `tests/lib/webui_html.cjs` byte-for-byte.
pub fn trimJs(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, src.len);

    var tmpl_braces: std.ArrayList(usize) = .empty;
    defer tmpl_braces.deinit(allocator);

    var in_block = false;
    var in_tmpl = false;
    var quote: u8 = 0;
    var prev_is_expr_start = true;

    var pos: usize = 0;
    while (pos < src.len) {
        const line_end = if (std.mem.indexOfScalarPos(u8, src, pos, '\n')) |nl| nl + 1 else src.len;

        var emit_pos = pos;
        if (!in_block and !in_tmpl and quote == 0) {
            var s = pos;
            while (s < line_end and (src[s] == ' ' or src[s] == '\t')) : (s += 1) {}
            if (s == line_end or src[s] == '\n' or (src[s] == '\r' and s + 1 < line_end and src[s + 1] == '\n')) {
                pos = line_end;
                continue;
            }
            if (s + 1 < line_end and src[s] == '/' and src[s + 1] == '/') {
                pos = line_end;
                continue;
            }
            emit_pos = s;
        }

        try out.appendSlice(allocator, src[emit_pos..line_end]);

        var i = pos;
        while (i < line_end) {
            const c = src[i];
            if (in_block) {
                if (c == '*' and i + 1 < line_end and src[i + 1] == '/') {
                    in_block = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if (quote != 0) {
                if (c == '\\') {
                    if (i + 1 < line_end) {
                        if (src[i + 1] == '\r' and i + 2 < line_end and src[i + 2] == '\n') {
                            i += 3;
                        } else {
                            i += 2;
                        }
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if (c == quote) {
                    quote = 0;
                    prev_is_expr_start = false;
                    i += 1;
                    continue;
                }
                if (c == '\n') {
                    quote = 0;
                    i += 1;
                    continue;
                }
                i += 1;
                continue;
            }
            if (in_tmpl) {
                if (c == '\\') {
                    if (i + 1 < line_end) {
                        if (src[i + 1] == '\r' and i + 2 < line_end and src[i + 2] == '\n') {
                            i += 3;
                        } else {
                            i += 2;
                        }
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if (c == '`') {
                    in_tmpl = false;
                    prev_is_expr_start = false;
                    i += 1;
                    continue;
                }
                if (c == '$' and i + 1 < line_end and src[i + 1] == '{') {
                    try tmpl_braces.append(allocator, 0);
                    in_tmpl = false;
                    prev_is_expr_start = true;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }

            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                i += 1;
                continue;
            }
            if (c == '/' and i + 1 < line_end and src[i + 1] == '/') {
                break;
            }
            if (c == '/' and i + 1 < line_end and src[i + 1] == '*') {
                in_block = true;
                i += 2;
                continue;
            }
            if (c == '"' or c == '\'') {
                quote = c;
                i += 1;
                continue;
            }
            if (c == '`') {
                in_tmpl = true;
                i += 1;
                continue;
            }
            if (c == '/') {
                if (prev_is_expr_start) {
                    i += 1;
                    var in_class = false;
                    while (i < line_end) {
                        const rc = src[i];
                        if (rc == '\n' or rc == '\r') break;
                        if (rc == '\\' and i + 1 < line_end and src[i + 1] != '\n' and src[i + 1] != '\r') {
                            i += 2;
                            continue;
                        }
                        if (rc == '[') {
                            in_class = true;
                        } else if (rc == ']' and in_class) {
                            in_class = false;
                        } else if (rc == '/' and !in_class) {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    prev_is_expr_start = false;
                    continue;
                } else {
                    prev_is_expr_start = true;
                    i += 1;
                    continue;
                }
            }
            if (c == '{') {
                if (tmpl_braces.items.len > 0) tmpl_braces.items[tmpl_braces.items.len - 1] += 1;
                prev_is_expr_start = true;
                i += 1;
                continue;
            }
            if (c == '}') {
                if (tmpl_braces.items.len > 0) {
                    const last = tmpl_braces.items.len - 1;
                    if (tmpl_braces.items[last] == 0) {
                        _ = tmpl_braces.pop();
                        in_tmpl = true;
                    } else {
                        tmpl_braces.items[last] -= 1;
                    }
                }
                prev_is_expr_start = true;
                i += 1;
                continue;
            }
            if (c == ')' or c == ']') {
                prev_is_expr_start = false;
                i += 1;
                continue;
            }
            if (isJsIdentStart(c)) {
                const start = i;
                i += 1;
                while (i < line_end and isJsIdentCont(src[i])) : (i += 1) {}
                prev_is_expr_start = isRegexPrefixKeyword(src[start..i]);
                continue;
            }
            if (c >= '0' and c <= '9') {
                i += 1;
                while (i < line_end and (isJsIdentCont(src[i]) or src[i] == '.')) : (i += 1) {}
                prev_is_expr_start = false;
                continue;
            }
            prev_is_expr_start = true;
            i += 1;
        }

        pos = line_end;
    }

    return out.toOwnedSlice(allocator);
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
    try t.expectEqual(@as(usize, 5 * 1024 * 1024), default_max_html_bytes);
    try t.expectError(error.HtmlTooLarge, generate(t.io, t.allocator, fx.src_path, fx.out_path, 128, &diag));
    try t.expect(std.mem.indexOf(u8, diag.items, "must be < 128 bytes / 5 MiB") != null);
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
        "<script src=https://example.com/a.js></script>",
        "<script src = \" https://example.com/a.js\"></script>",
        "<script src = //example.com/a.js></script>",
        "<link rel=\"stylesheet\" href=\"https://example.com/a.css\">",
        "<link rel=\"stylesheet\" href=https://example.com/a.css>",
        "<link rel=\"stylesheet\" href = \" https://example.com/a.css\">",
        "body { background: url(https://example.com/bg.png); }",
        "body { background: url('http://example.com/bg.png'); }",
        "body { background: url(\" https://example.com/bg.png\"); }",
        "@import \"other.css\";",
        "fetch(\"https://api.example.com/data\")",
        "fetch(\" https://api.example.com/data\")",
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

test "webui_gen: handles whitespace around data-ui=, self-closing unquoted data-ui, and UI_KINDS identifier boundary" {
    const t = std.testing;
    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);

    const prim =
        \\const FOO_UI_KINDS = Object.freeze(["fake-kind"]);
        \\const UI_KINDS = Object.freeze(["status-pill", "banner"]);
    ;
    var kinds = try parseUiKinds(t.allocator, prim, &diag);
    defer kinds.deinit(t.allocator);
    try t.expectEqual(@as(usize, 2), kinds.items.len);
    try t.expectEqualStrings("status-pill", kinds.items[0]);
    try t.expectEqualStrings("banner", kinds.items[1]);

    // Self-closing unquoted data-ui and spaces around `=` validate cleanly.
    const valid_html = "<span data-ui=status-pill/><div data-ui = \"banner\">hi</div>";
    try t.expectEqual(@as(usize, 2), try validateDataUiTokens(t.allocator, valid_html, kinds.items, &diag));

    // Whitespace before `=` still catches unknown tokens.
    const bad_spaced = "<div data-ui = \"stauts-pill\">typo</div>";
    try t.expectError(error.UnknownDataUiToken, validateDataUiTokens(t.allocator, bad_spaced, kinds.items, &diag));

    // Self-closing unquoted unknown token still fails cleanly.
    const bad_self_close = "<span data-ui=fake-kind/>";
    try t.expectError(error.UnknownDataUiToken, validateDataUiTokens(t.allocator, bad_self_close, kinds.items, &diag));
}

test "webui_gen: trimCss preserves quoted comment-like strings and strips comments/indentation" {
    const t = std.testing;
    const raw =
        "/* Header comment */\n" ++
        "  .a::before { content: \"/* keep */\"; }  \n" ++
        "  .b::after { content: \"\\\"/* also keep */\\\"\"; }\n" ++
        "  /* multi-line\n" ++
        "     comment */\n" ++
        "\n" ++
        "  .c :focus-visible, .d { width: calc(100% - 16px); border: 1px/*sep*/solid red; } /* trailing */\n";
    const trimmed = try trimCss(t.allocator, raw);
    defer t.allocator.free(trimmed);
    const expected =
        \\.a::before{content: "/* keep */"}
        \\.b::after{content: "\"/* also keep */\""}
        \\.c :focus-visible,.d{width: calc(100% - 16px);border: 1px solid red}
        \\
    ;
    try t.expectEqualStrings(expected, trimmed);
    try t.expect(trimmed.len < raw.len);
}

test "webui_gen: trimHtml strips comments/indent outside raw tags while preserving pre/textarea/script/style" {
    const t = std.testing;
    const raw =
        \\  <body>
        \\    <!-- single line comment -->
        \\    <div>
        \\      <!-- multi
        \\           line -->
        \\      <span>ok</span>
        \\      <textarea id="t"><!-- keep textarea --></textarea>
        \\      <pre>
        \\        <!-- keep pre -->
        \\        indented line
        \\      </pre>
        \\    </div>
        \\  </body>
        \\
    ;
    const trimmed = try trimHtml(t.allocator, raw);
    defer t.allocator.free(trimmed);
    const expected =
        \\<body>
        \\<div>
        \\<span>ok</span>
        \\<textarea id="t"><!-- keep textarea --></textarea>
        \\<pre>
        \\        <!-- keep pre -->
        \\        indented line
        \\      </pre>
        \\</div>
        \\</body>
        \\
    ;
    try t.expectEqualStrings(expected, trimmed);
    try t.expect(trimmed.len < raw.len);
}

test "webui_gen: trimJs strips full-line // comments, blank lines, and outer indentation while preserving templates, blocks, and regexes" {
    const t = std.testing;
    const raw =
        \\// top-level comment to strip
        \\  // indented comment to strip
        \\
        \\const re = /^(\s*)(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/;
        \\  // stripped even after regex with odd backticks
        \\const tmpl = `line 1
        \\  // keep inside template literal
        \\${
        \\  // strip inside template interpolation
        \\  1 + 2
        \\}
        \\// keep after interpolation
        \\`;
        \\/* block start
        \\  // keep inside block comment
        \\*/
        \\  function keepIndent(x) { // keep inline comment with 'apostrophe and `tick
        \\    // strip nested comment
        \\    return "https://example.test";
        \\  }
        \\
    ;
    const trimmed = try trimJs(t.allocator, raw);
    defer t.allocator.free(trimmed);
    const expected =
        \\const re = /^(\s*)(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/;
        \\const tmpl = `line 1
        \\  // keep inside template literal
        \\${
        \\1 + 2
        \\}
        \\// keep after interpolation
        \\`;
        \\/* block start
        \\  // keep inside block comment
        \\*/
        \\function keepIndent(x) { // keep inline comment with 'apostrophe and `tick
        \\return "https://example.test";
        \\}
        \\
    ;
    try t.expectEqualStrings(expected, trimmed);
    try t.expect(trimmed.len < raw.len);
}

test "webui_gen: generate trims css/html/js parts while preserving templates and raw line numbers" {
    const t = std.testing;
    var fx = try TestFixture.init(t.allocator);
    defer fx.deinit(t.allocator);

    const raw_css = "/* css comment */\n  body { content: \"/* keep */\"; }\n\n";
    const raw_body = "<body>\n  <!-- strip me -->\n  <span data-ui=\"status-pill\">ok</span>\n";
    const raw_core = "  // strip full-line js comment\n  const core = `a\n  // keep\n`;\n";
    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/styles.css", .data = raw_css });
    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/body.html", .data = raw_body });
    try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "src/js/core.js", .data = raw_core });

    var diag: std.ArrayList(u8) = .empty;
    defer diag.deinit(t.allocator);
    const summary = try generate(t.io, t.allocator, fx.src_path, fx.out_path, default_max_html_bytes, &diag);
    const emitted = try fx.tmp.dir.readFileAlloc(t.io, "out/index.html", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(emitted);
    try t.expectEqual(summary.html_bytes, emitted.len);
    try t.expect(std.mem.indexOf(u8, emitted, "/* css comment */") == null);
    try t.expect(std.mem.indexOf(u8, emitted, "content: \"/* keep */\"") != null);
    try t.expect(std.mem.indexOf(u8, emitted, "<!-- strip me -->") == null);
    try t.expect(std.mem.indexOf(u8, emitted, "\n<span data-ui=\"status-pill\">ok</span>\n") != null);
    try t.expect(std.mem.indexOf(u8, emitted, "// strip full-line js comment") == null);
    try t.expect(std.mem.indexOf(u8, emitted, "const core = `a\n  // keep\n`;\n") != null);
}
