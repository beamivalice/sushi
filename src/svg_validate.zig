//! Strict pure-Zig SVG extraction, XXE refusal, and XML well-formedness verification.
//!
//! Security boundary (locked in unlimited-svg-design.md):
//! - Never attempts partial/regex HTML/SVG sanitization on the backend (the browser owns
//!   DOMParser + TreeWalker visual sanitization and `<img src="blob:...">` isolation).
//! - Refuses `<!DOCTYPE` and `<!ENTITY` (XXE / billion-laughs prevention).
//! - Verifies UTF-8 validity, legal XML 1.0 characters, valid entity/char references, unique
//!   attributes per element, balanced element tags, properly quoted attributes, well-formed
//!   comments/CDATA/PIs, and a single balanced `<svg ...>...</svg>` (or self-closing `<svg .../>`)
//!   root so truncated or malformed XML is never reported as valid.
const std = @import("std");

pub const ElementCounts = struct {
    path: u32 = 0,
    rect: u32 = 0,
    circle: u32 = 0,
    ellipse: u32 = 0,
    line: u32 = 0,
    polyline: u32 = 0,
    polygon: u32 = 0,
    text: u32 = 0,
    g: u32 = 0,
    other: u32 = 0,

    pub fn total(self: ElementCounts) u32 {
        return self.path + self.rect + self.circle + self.ellipse + self.line +
            self.polyline + self.polygon + self.text + self.g + self.other;
    }
};

pub const ErrorKind = enum {
    none,
    missing_svg,
    truncated,
    xxe_forbidden,
    malformed_xml,
};

pub const Analysis = struct {
    /// Slice into the caller's input buffer holding `<svg ...>...</svg>` or `<svg .../>`, or null if missing/truncated.
    svg: ?[]const u8 = null,
    /// True iff `svg != null`, no `<!DOCTYPE`/`<!ENTITY`, and strict XML well-formedness passed.
    valid_xml: bool = false,
    /// True if generation hit length limit or no closing `</svg>` (or self-closing `/>`) was found.
    truncated: bool = false,
    /// Specific failure reason when `!valid_xml`.
    err: ErrorKind = .none,
    /// Extracted `viewBox` attribute value on the root `<svg>` element (slice into input buffer).
    view_box: ?[]const u8 = null,
    /// Element breakdown counted across the SVG document.
    elements: ElementCounts = .{},
};

fn isXmlNameStart(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or c == '_' or c == ':' or c >= 0x80;
}

fn isXmlNameChar(c: u8) bool {
    return isXmlNameStart(c) or (c >= '0' and c <= '9') or c == '-' or c == '.';
}

fn isXmlSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isIllegalXmlControl(c: u8) bool {
    return c < 0x20 and c != '\t' and c != '\r' and c != '\n';
}

fn isValidXml10Codepoint(cp: u32) bool {
    return cp == 0x09 or cp == 0x0A or cp == 0x0D or
        (cp >= 0x20 and cp <= 0xD7FF) or
        (cp >= 0xE000 and cp <= 0xFFFD) or
        (cp >= 0x10000 and cp <= 0x10FFFF);
}

/// Validates an XML entity or character reference starting at `s[pos] == '&'`.
/// Returns index immediately after `;` if valid, or `null` if malformed/unknown.
fn scanEntityRef(s: []const u8, pos: usize) ?usize {
    const semi = std.mem.indexOfScalarPos(u8, s, pos + 1, ';') orelse return null;
    const body = s[pos + 1 .. semi];
    if (body.len == 0 or body.len > 16) return null;
    if (body[0] == '#') {
        if (body.len < 2) return null;
        if (body[1] == 'x') {
            if (body.len < 3) return null;
            const cp = std.fmt.parseInt(u32, body[2..], 16) catch return null;
            if (!isValidXml10Codepoint(cp)) return null;
            return semi + 1;
        }
        const cp = std.fmt.parseInt(u32, body[1..], 10) catch return null;
        if (!isValidXml10Codepoint(cp)) return null;
        return semi + 1;
    }
    if (std.mem.eql(u8, body, "amp") or std.mem.eql(u8, body, "lt") or std.mem.eql(u8, body, "gt") or
        std.mem.eql(u8, body, "quot") or std.mem.eql(u8, body, "apos"))
    {
        return semi + 1;
    }
    return null;
}

fn asciiStartsWithIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (haystack.len < needle.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..needle.len], needle);
}

fn containsForbiddenDecl(s: []const u8) bool {
    var i: usize = 0;
    while (i + 2 < s.len) : (i += 1) {
        if (s[i] == '<' and s[i + 1] == '!') {
            const rest = s[i + 2 ..];
            if (asciiStartsWithIgnoreCase(rest, "DOCTYPE") or asciiStartsWithIgnoreCase(rest, "ENTITY")) {
                return true;
            }
        }
    }
    return false;
}

fn findSvgStart(raw: []const u8) ?usize {
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, raw, i, "<svg")) |pos| {
        const after = pos + 4;
        if (after < raw.len and (isXmlSpace(raw[after]) or raw[after] == '>' or raw[after] == '/')) {
            return pos;
        }
        i = after;
    }
    return null;
}

fn findSvgEnd(raw: []const u8, start: usize) ?usize {
    // Handle self-closing root `<svg .../>` first by scanning past quoted attributes.
    var k: usize = start + 4;
    var quote: u8 = 0;
    while (k < raw.len) : (k += 1) {
        const c = raw[k];
        if (quote != 0) {
            if (c == quote) quote = 0;
            continue;
        }
        if (c == '"' or c == '\'') {
            quote = c;
        } else if (c == '>') {
            if (k > start + 4 and raw[k - 1] == '/') return k + 1;
            break;
        }
    }
    // Otherwise find matching closing `</svg>` (last occurrence handles nested `<svg>`).
    var last: ?usize = null;
    var i: usize = start;
    while (std.mem.indexOfPos(u8, raw, i, "</svg")) |pos| {
        var j = pos + 5;
        while (j < raw.len and isXmlSpace(raw[j])) j += 1;
        if (j < raw.len and raw[j] == '>') {
            last = j + 1;
            i = j + 1;
        } else {
            i = pos + 5;
        }
    }
    return last;
}

fn countElement(counts: *ElementCounts, name: []const u8) void {
    // Strip optional namespace prefix (e.g. `svg:path` -> `path`).
    const local = if (std.mem.lastIndexOfScalar(u8, name, ':')) |c| name[c + 1 ..] else name;
    if (std.mem.eql(u8, local, "path")) {
        counts.path += 1;
    } else if (std.mem.eql(u8, local, "rect")) {
        counts.rect += 1;
    } else if (std.mem.eql(u8, local, "circle")) {
        counts.circle += 1;
    } else if (std.mem.eql(u8, local, "ellipse")) {
        counts.ellipse += 1;
    } else if (std.mem.eql(u8, local, "line")) {
        counts.line += 1;
    } else if (std.mem.eql(u8, local, "polyline")) {
        counts.polyline += 1;
    } else if (std.mem.eql(u8, local, "polygon")) {
        counts.polygon += 1;
    } else if (std.mem.eql(u8, local, "text")) {
        counts.text += 1;
    } else if (std.mem.eql(u8, local, "g")) {
        counts.g += 1;
    } else if (!std.mem.eql(u8, local, "svg")) {
        counts.other += 1;
    }
}

/// Extracts `<svg ...>...</svg>` (or `<svg .../>`) from `raw`, refuses XXE declarations, validates
/// XML 1.0 well-formedness, parses root `viewBox`, and counts SVG primitives. Zero heap allocations.
pub fn analyze(raw: []const u8, hit_length_limit: bool) Analysis {
    var out: Analysis = .{ .truncated = hit_length_limit };
    if (containsForbiddenDecl(raw)) {
        out.err = .xxe_forbidden;
        return out;
    }
    const start = findSvgStart(raw) orelse {
        out.err = if (hit_length_limit) .truncated else .missing_svg;
        out.truncated = hit_length_limit;
        return out;
    };
    const end = findSvgEnd(raw, start) orelse {
        out.truncated = true;
        out.err = .truncated;
        return out;
    };
    const svg = raw[start..end];
    out.svg = svg;

    // XML 1.0 requires valid UTF-8 and forbids ASCII control bytes outside TAB/LF/CR.
    if (!std.unicode.utf8ValidateSlice(svg)) {
        out.err = .malformed_xml;
        return out;
    }
    for (svg) |c| {
        if (isIllegalXmlControl(c)) {
            out.err = .malformed_xml;
            return out;
        }
    }

    // Strict single-pass XML well-formedness check over `svg`.
    var stack: [128][]const u8 = undefined;
    var depth: usize = 0;
    var root_closed = false;
    var seen_root = false;
    var i: usize = 0;

    while (i < svg.len) {
        if (svg[i] != '<') {
            if (root_closed and !isXmlSpace(svg[i])) {
                out.err = .malformed_xml;
                return out;
            }
            // Reject stray unescaped `]]>` in text content.
            if (svg[i] == ']' and i + 2 < svg.len and svg[i + 1] == ']' and svg[i + 2] == '>') {
                out.err = .malformed_xml;
                return out;
            }
            if (svg[i] == '&') {
                const next_pos = scanEntityRef(svg, i) orelse {
                    out.err = .malformed_xml;
                    return out;
                };
                i = next_pos;
                continue;
            }
            i += 1;
            continue;
        }
        if (i + 1 >= svg.len) {
            out.err = .malformed_xml;
            return out;
        }
        const next = svg[i + 1];
        // Comment `<!-- ... -->` or CDATA `<![CDATA[ ... ]]>` (DOCTYPE/ENTITY already refused above).
        if (next == '!') {
            if (std.mem.startsWith(u8, svg[i..], "<!--")) {
                const close = std.mem.indexOfPos(u8, svg, i + 4, "-->") orelse {
                    out.err = .malformed_xml;
                    return out;
                };
                // XML forbids `--` inside comment body and trailing `-` immediately before `-->`.
                const body = svg[i + 4 .. close];
                if (std.mem.indexOf(u8, body, "--") != null or (body.len > 0 and body[body.len - 1] == '-')) {
                    out.err = .malformed_xml;
                    return out;
                }
                i = close + 3;
                continue;
            }
            if (std.mem.startsWith(u8, svg[i..], "<![CDATA[")) {
                if (depth == 0) {
                    out.err = .malformed_xml;
                    return out;
                }
                const close = std.mem.indexOfPos(u8, svg, i + 9, "]]>") orelse {
                    out.err = .malformed_xml;
                    return out;
                };
                i = close + 3;
                continue;
            }
            out.err = .malformed_xml;
            return out;
        }
        // Processing instruction `<?target ...?>` (forbid empty target and mid-document `<?xml ...?>`).
        if (next == '?') {
            const close = std.mem.indexOfPos(u8, svg, i + 2, "?>") orelse {
                out.err = .malformed_xml;
                return out;
            };
            const target_start = i + 2;
            if (target_start >= close or !isXmlNameStart(svg[target_start])) {
                out.err = .malformed_xml;
                return out;
            }
            var t_end = target_start + 1;
            while (t_end < close and isXmlNameChar(svg[t_end])) t_end += 1;
            const target = svg[target_start..t_end];
            if (std.ascii.eqlIgnoreCase(target, "xml")) {
                out.err = .malformed_xml;
                return out;
            }
            if (t_end < close and !isXmlSpace(svg[t_end])) {
                out.err = .malformed_xml;
                return out;
            }
            i = close + 2;
            continue;
        }
        // Closing tag `</name>`
        if (next == '/') {
            const name_start = i + 2;
            if (name_start >= svg.len or !isXmlNameStart(svg[name_start])) {
                out.err = .malformed_xml;
                return out;
            }
            var j = name_start + 1;
            while (j < svg.len and isXmlNameChar(svg[j])) j += 1;
            const tag_name = svg[name_start..j];
            while (j < svg.len and isXmlSpace(svg[j])) j += 1;
            if (j >= svg.len or svg[j] != '>') {
                out.err = .malformed_xml;
                return out;
            }
            if (depth == 0 or !std.mem.eql(u8, stack[depth - 1], tag_name)) {
                out.err = .malformed_xml;
                return out;
            }
            depth -= 1;
            if (depth == 0) root_closed = true;
            i = j + 1;
            continue;
        }
        // Opening or self-closing tag `<name attrs...>`
        if (root_closed) {
            out.err = .malformed_xml;
            return out;
        }
        const name_start = i + 1;
        if (!isXmlNameStart(svg[name_start])) {
            out.err = .malformed_xml;
            return out;
        }
        var j = name_start + 1;
        while (j < svg.len and isXmlNameChar(svg[j])) j += 1;
        const tag_name = svg[name_start..j];
        const is_root = !seen_root;
        seen_root = true;

        var seen_attrs: [64][]const u8 = undefined;
        var seen_attr_count: usize = 0;
        var self_closing = false;
        while (j < svg.len) {
            const ws_start = j;
            while (j < svg.len and isXmlSpace(svg[j])) j += 1;
            if (j >= svg.len) {
                out.err = .malformed_xml;
                return out;
            }
            if (svg[j] == '>') {
                j += 1;
                break;
            }
            if (svg[j] == '/') {
                if (j + 1 >= svg.len or svg[j + 1] != '>') {
                    out.err = .malformed_xml;
                    return out;
                }
                self_closing = true;
                j += 2;
                break;
            }
            // Attributes must be separated from tag name / previous attribute by whitespace.
            if (j == ws_start) {
                out.err = .malformed_xml;
                return out;
            }
            if (!isXmlNameStart(svg[j])) {
                out.err = .malformed_xml;
                return out;
            }
            const attr_start = j;
            j += 1;
            while (j < svg.len and isXmlNameChar(svg[j])) j += 1;
            const attr_name = svg[attr_start..j];
            for (seen_attrs[0..seen_attr_count]) |prev| {
                if (std.mem.eql(u8, prev, attr_name)) {
                    out.err = .malformed_xml;
                    return out;
                }
            }
            if (seen_attr_count < seen_attrs.len) {
                seen_attrs[seen_attr_count] = attr_name;
                seen_attr_count += 1;
            }
            while (j < svg.len and isXmlSpace(svg[j])) j += 1;
            if (j >= svg.len or svg[j] != '=') {
                out.err = .malformed_xml;
                return out;
            }
            j += 1;
            while (j < svg.len and isXmlSpace(svg[j])) j += 1;
            if (j >= svg.len or (svg[j] != '"' and svg[j] != '\'')) {
                out.err = .malformed_xml;
                return out;
            }
            const quote = svg[j];
            j += 1;
            const val_start = j;
            while (j < svg.len and svg[j] != quote) {
                if (svg[j] == '<') {
                    out.err = .malformed_xml;
                    return out;
                }
                if (svg[j] == '&') {
                    const next_pos = scanEntityRef(svg, j) orelse {
                        out.err = .malformed_xml;
                        return out;
                    };
                    if (next_pos > svg.len) {
                        out.err = .malformed_xml;
                        return out;
                    }
                    j = next_pos;
                    continue;
                }
                j += 1;
            }
            if (j >= svg.len) {
                out.err = .malformed_xml;
                return out;
            }
            const attr_val = svg[val_start..j];
            j += 1;
            if (is_root and std.mem.eql(u8, attr_name, "viewBox")) {
                out.view_box = attr_val;
            }
        }

        countElement(&out.elements, tag_name);
        if (!self_closing) {
            if (depth >= stack.len) {
                out.err = .malformed_xml;
                return out;
            }
            stack[depth] = tag_name;
            depth += 1;
        } else if (depth == 0) {
            root_closed = true;
        }
        i = j;
    }

    if (depth != 0 or !root_closed) {
        out.err = if (hit_length_limit) .truncated else .malformed_xml;
        return out;
    }
    out.valid_xml = true;
    out.err = .none;
    return out;
}

test "svg_validate: valid oracle SVG parses viewBox and counts primitives" {
    const sample =
        \\<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
        \\  <g id="bg"><path fill="#fff" d="M0 0H1024V1024H0Z"/></g>
        \\  <rect x="10" y="20" width="100" height="50"/>
        \\  <circle cx="50" cy="50" r="20"/>
        \\  <text x="1" y="2">A &amp; B &#x20;&#65;</text>
        \\</svg>
    ;
    const res = analyze(sample, false);
    try std.testing.expect(res.valid_xml);
    try std.testing.expect(!res.truncated);
    try std.testing.expectEqual(ErrorKind.none, res.err);
    try std.testing.expectEqualStrings("0 0 1024 1024", res.view_box.?);
    try std.testing.expectEqual(@as(u32, 1), res.elements.g);
    try std.testing.expectEqual(@as(u32, 1), res.elements.path);
    try std.testing.expectEqual(@as(u32, 1), res.elements.rect);
    try std.testing.expectEqual(@as(u32, 1), res.elements.circle);
    try std.testing.expectEqual(@as(u32, 1), res.elements.text);

    // Self-closing root `<svg .../>` is valid XML
    const empty_root = "<svg viewBox=\"0 0 1024 1024\"/>";
    const r_empty = analyze(empty_root, false);
    try std.testing.expect(r_empty.valid_xml);
    try std.testing.expectEqualStrings("0 0 1024 1024", r_empty.view_box.?);
}

test "svg_validate: refuses XXE, truncated XML, bad entities, duplicate attrs, control bytes, and invalid PIs" {
    const xxe = "<!DOCTYPE svg [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><svg viewBox=\"0 0 10 10\"></svg>";
    const r_xxe = analyze(xxe, false);
    try std.testing.expect(!r_xxe.valid_xml);
    try std.testing.expectEqual(ErrorKind.xxe_forbidden, r_xxe.err);

    const trunc = "<svg viewBox=\"0 0 1024 1024\"><g><path d=\"M0 0";
    const r_trunc = analyze(trunc, true);
    try std.testing.expect(!r_trunc.valid_xml);
    try std.testing.expect(r_trunc.truncated);
    try std.testing.expectEqual(ErrorKind.truncated, r_trunc.err);

    const bad = "<svg viewBox=\"0 0 10 10\"><g><path d=\"M0 0\"></g></svg>";
    const r_bad = analyze(bad, false);
    try std.testing.expect(!r_bad.valid_xml);
    try std.testing.expectEqual(ErrorKind.malformed_xml, r_bad.err);

    try std.testing.expect(!analyze("<svg viewBox=0><path d=\"M0 0\"/></svg>", false).valid_xml);
    try std.testing.expect(!analyze("<svg viewBox=\"0 0 10 10\"><text>A & B</text></svg>", false).valid_xml);
    try std.testing.expect(!analyze("<svg viewBox=\"0 0 10 10\"><path d=\"M0 0\" d=\"M1 1\"/></svg>", false).valid_xml);
    try std.testing.expect(!analyze("<svg viewBox=\"0 0 10 10\"><text>a\x00b</text></svg>", false).valid_xml);
    try std.testing.expect(!analyze("<svg viewBox=\"0 0 10 10\"><?xml version=\"1.0\"?></svg>", false).valid_xml);
    try std.testing.expect(!analyze("<svg viewBox=\"0 0 10 10\"><??></svg>", false).valid_xml);
}
