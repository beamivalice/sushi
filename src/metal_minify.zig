//! Metal source minifier. Stock MLX rebuilds and hashes a custom kernel's whole source and header on every launch, so
//! on a host without the host-overhead patch the bytes handed to `mlx_fast_metal_kernel_new` are a per-token cost.
//! Minifying changes no token the compiler sees: it drops comments, indentation, blank lines and the spaces around
//! `{ } ; , ( ) [ ]`, and keeps every preprocessor line on a line of its own with its spacing collapsed to single
//! spaces (a macro's `F(x)` and `F (x)` differ). String and character literals are copied verbatim.
const std = @import("std");

/// The minified text of `src` as a NUL-terminated copy; ends in a newline unless empty. The caller frees it.
pub fn minify(alloc: std.mem.Allocator, src: []const u8) ![:0]u8 {
    var spliced: std.ArrayList(u8) = .empty;
    defer spliced.deinit(alloc);
    try spliced.ensureTotalCapacity(alloc, src.len);
    var i: usize = 0;
    while (i < src.len) : (i += 1) {
        if (src[i] == '\\') {
            if (i + 1 < src.len and src[i + 1] == '\n') {
                i += 1;
                continue;
            }
            if (i + 2 < src.len and src[i + 1] == '\r' and src[i + 2] == '\n') {
                i += 2;
                continue;
            }
        }
        spliced.appendAssumeCapacity(src[i]);
    }
    const s = spliced.items;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, s.len + 1);
    var at_line_start = true;
    var directive = false;
    var space = false;
    i = 0;
    while (i < s.len) {
        const c = s[i];
        switch (c) {
            ' ', '\t', '\r', 0x0b, 0x0c => {
                space = true;
                i += 1;
            },
            '\n' => {
                if (directive) {
                    out.appendAssumeCapacity('\n');
                    directive = false;
                }
                at_line_start = true;
                space = true;
                i += 1;
            },
            '/' => if (i + 1 < s.len and s[i + 1] == '/') {
                while (i < s.len and s[i] != '\n') i += 1;
                space = true;
            } else if (i + 1 < s.len and s[i + 1] == '*') {
                i = if (std.mem.indexOfPos(u8, s, i + 2, "*/")) |e| e + 2 else s.len;
                space = true;
            } else {
                try token(alloc, &out, c, &space, directive);
                at_line_start = false;
                i += 1;
            },
            '"', '\'' => {
                const next_ch: ?u8 = if (i + 1 < s.len) s[i + 1] else null;
                const separator = c == '\'' and isDigitSeparator(out.items, space, next_ch);
                try token(alloc, &out, c, &space, directive);
                at_line_start = false;
                i += 1;
                if (separator) continue;
                while (i < s.len and s[i] != c and s[i] != '\n') {
                    const step: usize = if (s[i] == '\\' and i + 1 < s.len and s[i + 1] != '\n') 2 else 1;
                    try out.appendSlice(alloc, s[i..@min(i + step, s.len)]);
                    i += step;
                }
                if (i < s.len and s[i] == c) {
                    try out.append(alloc, c);
                    i += 1;
                }
            },
            '#' => {
                if (at_line_start) {
                    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(alloc, '\n');
                    directive = true;
                    space = false;
                    try out.append(alloc, '#');
                } else try token(alloc, &out, c, &space, directive);
                at_line_start = false;
                i += 1;
            },
            else => {
                try token(alloc, &out, c, &space, directive);
                at_line_start = false;
                i += 1;
            },
        }
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(alloc, '\n');
    return out.toOwnedSliceSentinel(alloc, 0);
}

fn isPunct(c: u8) bool {
    return switch (c) {
        '{', '}', ';', ',', '(', ')', '[', ']' => true,
        else => false,
    };
}

fn isOp(c: u8) bool {
    return switch (c) {
        '+', '-', '*', '/', '%', '&', '|', '^', '~', '!', '<', '>', '=', '?', ':' => true,
        else => false,
    };
}

/// Whether the space between `last` and `c` can go without joining two tokens: a bracket or an operator on exactly
/// one side, and not into a number's exponent (`0x1E - 1` must not become the one token `0x1E-1`).
fn spaceIsOptional(items: []const u8, c: u8) bool {
    const last = items[items.len - 1];
    if (isPunct(c) or isPunct(last)) return true;
    if (isOp(c) == isOp(last)) return false;
    if ((c == '+' or c == '-') and std.mem.indexOfScalar(u8, "eEpP", last) != null) {
        var start = items.len;
        while (start > 0 and (isIdentChar(items[start - 1]) or items[start - 1] == '.' or items[start - 1] == '\'')) start -= 1;
        if (start < items.len and std.ascii.isDigit(items[start])) return false;
    }
    return true;
}

fn token(alloc: std.mem.Allocator, out: *std.ArrayList(u8), c: u8, space: *bool, directive: bool) !void {
    const items = out.items;
    if (space.* and items.len > 0 and items[items.len - 1] != '\n' and (directive or !spaceIsOptional(items, c))) {
        try out.append(alloc, ' ');
    }
    space.* = false;
    try out.append(alloc, c);
}

fn expectMinified(src: []const u8, want: []const u8) !void {
    const got = try minify(std.testing.allocator, src);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings(want, got);
}

test "metal minify drops comments and indentation and joins statements" {
    try expectMinified(
        \\// header
        \\static inline float f(float a, float b) {
        \\    /* sum */
        \\    float c = a + b;   // trailing
        \\
        \\    return c * 2.0f;
        \\}
    , "static inline float f(float a,float b){float c=a+b;return c*2.0f;}\n");
}

test "metal minify keeps preprocessor lines on their own lines with collapsed spacing" {
    try expectMinified(
        \\int a;
        \\  #define  F(x)   ((x) + 1)
        \\#if  defined(FOO)  &&  1
        \\int b;
        \\#endif
        \\int c;
    , "int a;\n#define F(x) ((x) + 1)\n#if defined(FOO) && 1\nint b;\n#endif\nint c;\n");
}

test "metal minify tells a function-like macro from an object-like one" {
    try expectMinified("#define F(x) x\n#define G (x)\n", "#define F(x) x\n#define G (x)\n");
}

test "metal minify honours // inside a block comment and /* inside a line comment" {
    try expectMinified("int a; /* x // y */ int b; // p /* q\nint c; /* z */", "int a;int b;int c;\n");
}

test "metal minify splices a continuation before it reads comments and directives" {
    try expectMinified("#define M(a) \\\n    do { \\\n        a; \\\n    } while (0)\nint x;\n", "#define M(a) do { a; } while (0)\nint x;\n");
    try expectMinified("#define M 1 // note \\\n still the comment\nint y;\n", "#define M 1\nint y;\n");
    try expectMinified("int a\\\r\nb;", "int ab;\n");
}

test "metal minify copies string and character literals verbatim" {
    try expectMinified("const char* s = \"a  //  /* b  \";\nchar c = '\"'; char d = '\\'';", "const char*s=\"a  //  /* b  \";char c='\"';char d='\\'';\n");
}

test "metal minify keeps a digit separator out of the character-literal path" {
    try expectMinified("uint n = 1'000;  // k\nuint m = 2;", "uint n=1'000;uint m=2;\n");
}

test "metal minify keeps spaces that separate tokens" {
    try expectMinified("a = b - -c; d = e < < f; x = y > > z; if (a) else (b);", "a=b- -c;d=e< <f;x=y> >z;if(a)else(b);\n");
    try expectMinified("template <typename T, int N>\nstruct S { T v[N]; };", "template<typename T,int N>struct S{T v[N];};\n");
    try expectMinified("[[kernel]] void k(\n  device float* o [[buffer(0)]],\n  uint i [[thread_position_in_grid]]) {\n}", "[[kernel]]void k(device float*o[[buffer(0)]],uint i[[thread_position_in_grid]]){}\n");
}

test "metal minify joins operators to their operands but not into one token" {
    try expectMinified("x = a * -b / (c % d) ? e : f;", "x=a* -b/(c%d)?e:f;\n");
    try expectMinified("uint a = 0x1E - 1u;  float b = 1e-3f + 2.0f;  uint c = N - 1u;", "uint a=0x1E -1u;float b=1e-3f+2.0f;uint c=N-1u;\n");
    try expectMinified("a = b / *p; c = d / /* x */ e;", "a=b/ *p;c=d/e;\n");
}

test "metal minify keeps a directive after a block comment that spans lines" {
    try expectMinified("/* a\n b */ #define X 1\nint z;", "#define X 1\nint z;\n");
}

test "metal minify of an empty or blank input is empty" {
    try expectMinified("", "");
    try expectMinified("  \n\t\n// only a comment\n", "");
}

test "metal minify is idempotent" {
    const text =
        \\#define M(a) \
        \\  ((a) * 2)
        \\// c
        \\constant float t[3] = { 1.0f, 2.0f, 3.0f };
        \\inline float g(float x) { return M(x) + t[1]; }
    ;
    const once = try minify(std.testing.allocator, text);
    defer std.testing.allocator.free(once);
    try expectMinified(once, once);
}

/// `header` without the top-level helpers that neither `source` nor anything they keep refers to; `header` and
/// `source` are minified text. A definition is dropped only when it is a struct, a `using` alias or a function whose
/// name appears nowhere in the live text, and all definitions of one name (overloads, specializations) stand or fall
/// together. Anything it cannot read as such stays, and so does the whole header when its braces do not balance or a
/// macro pastes tokens.
pub fn shake(alloc: std.mem.Allocator, header: []const u8, source: []const u8) ![:0]u8 {
    if (hasTokenPasteDirective(source) or hasTokenPasteDirective(header)) return alloc.dupeSentinel(u8, header, 0);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const items = (try splitItems(arena, header)) orelse return alloc.dupeSentinel(u8, header, 0);

    var live: std.StringHashMapUnmanaged(void) = .empty;
    try addIdents(arena, &live, source);
    const kept = try arena.alloc(bool, items.len);
    for (items, kept) |item, *k| {
        k.* = item.name == null;
        if (k.*) try addIdents(arena, &live, item.text);
    }
    var again = true;
    while (again) {
        again = false;
        for (items, kept) |item, *k| {
            if (k.* or !live.contains(item.name.?)) continue;
            k.* = true;
            again = true;
            try addIdents(arena, &live, item.text);
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (items, kept) |item, k| {
        if (!k) continue;
        if (item.directive and out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(alloc, '\n');
        try out.appendSlice(alloc, item.text);
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(alloc, '\n');
    return out.toOwnedSliceSentinel(alloc, 0);
}

const Item = struct {
    text: []const u8,
    directive: bool,
    /// Set only for a definition that may be dropped.
    name: ?[]const u8,
};

fn isIdentStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_';
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// True iff `'` at the current position is a C++14 digit separator inside a numeric literal rather
/// than the start of a character literal (so `return '+'`, `L'a'`, `u8'a'` return false while
/// `1'000`, `0x1'000`, `0b1010'0101`, `.2'3`, `1e+1'0` return true).
fn isDigitSeparator(buf: []const u8, pending_space: bool, next_ch: ?u8) bool {
    if (pending_space or buf.len == 0) return false;
    const next = next_ch orelse return false;
    if (!std.ascii.isHex(next)) return false;
    if (!std.ascii.isHex(buf[buf.len - 1])) return false;
    var start = buf.len;
    while (start > 0 and (isIdentChar(buf[start - 1]) or buf[start - 1] == '\'' or buf[start - 1] == '.')) {
        start -= 1;
    }
    if (buf[start] == '.') return start + 1 < buf.len and std.ascii.isDigit(buf[start + 1]);
    return std.ascii.isDigit(buf[start]);
}

fn hasTokenPasteDirective(text: []const u8) bool {
    var in_directive = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (!in_directive) {
            const trimmed = std.mem.trimStart(u8, line, " \t");
            if (trimmed.len == 0 or trimmed[0] != '#') continue;
            in_directive = true;
        }
        if (std.mem.indexOf(u8, line, "##") != null) return true;
        in_directive = line.len > 0 and line[line.len - 1] == '\\';
    }
    return false;
}

/// The next identifier of `s` at or after `i.*`; numbers are skipped whole so `0x1E`, `1u` or `0x1'f00` yield none.
fn nextIdent(s: []const u8, i: *usize) ?[]const u8 {
    while (i.* < s.len) {
        const c = s[i.*];
        if (std.ascii.isDigit(c)) {
            while (i.* < s.len and (isIdentChar(s[i.*]) or s[i.*] == '.' or
                (s[i.*] == '\'' and i.* + 1 < s.len and std.ascii.isHex(s[i.* + 1])))) i.* += 1;
        } else if (isIdentStart(c)) {
            const start = i.*;
            while (i.* < s.len and isIdentChar(s[i.*])) i.* += 1;
            return s[start..i.*];
        } else i.* += 1;
    }
    return null;
}

fn addIdents(arena: std.mem.Allocator, live: *std.StringHashMapUnmanaged(void), text: []const u8) !void {
    var i: usize = 0;
    while (nextIdent(text, &i)) |id| try live.put(arena, id, {});
}

/// `text` as top-level items, or null when it cannot be read as such: unbalanced braces or parentheses, or a macro
/// that pastes tokens.
fn splitItems(arena: std.mem.Allocator, text: []const u8) !?[]Item {
    var items: std.ArrayList(Item) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '\n' or text[i] == ' ') {
            i += 1;
            continue;
        }
        if (text[i] == '#') {
            const end = std.mem.indexOfScalarPos(u8, text, i, '\n') orelse text.len;
            const line = text[i..end];
            if (std.mem.indexOf(u8, line, "##") != null) return null;
            try items.append(arena, .{ .text = text[i..@min(end + 1, text.len)], .directive = true, .name = null });
            i = end + 1;
            continue;
        }
        var depth: usize = 0;
        var parens: usize = 0;
        var head_end: ?usize = null;
        var j = i;
        const end: usize = scan: while (j < text.len) : (j += 1) {
            switch (text[j]) {
                '"', '\'' => {
                    const q = text[j];
                    if (q == '\'' and isDigitSeparator(text[0..j], false, if (j + 1 < text.len) text[j + 1] else null)) continue;
                    j += 1;
                    while (j < text.len and text[j] != q and text[j] != '\n') {
                        j += if (text[j] == '\\' and j + 1 < text.len and text[j + 1] != '\n') 2 else 1;
                    }
                },
                '(' => parens += 1,
                ')' => {
                    if (parens == 0) return null;
                    parens -= 1;
                },
                '{' => {
                    if (depth == 0 and head_end == null) head_end = j;
                    depth += 1;
                },
                '}' => {
                    if (depth == 0) return null;
                    depth -= 1;
                    if (depth == 0 and parens == 0) {
                        const head = text[i..head_end.?];
                        const after = std.mem.indexOfNone(u8, text[j + 1 ..], " ") orelse text.len - j - 1;
                        const semi = j + 1 + after < text.len and text[j + 1 + after] == ';';
                        if (semi) break :scan j + 1 + after;
                        if (std.mem.indexOfScalar(u8, head, '=') != null or hasWord(head, "struct") or hasWord(head, "class") or hasWord(head, "enum") or hasWord(head, "union")) {
                            j = std.mem.indexOfScalarPos(u8, text, j, ';') orelse return null;
                            break :scan j;
                        }
                        break :scan j;
                    }
                },
                ';' => if (depth == 0 and parens == 0) break :scan j,
                else => {},
            }
        } else return null;
        const body = text[i .. end + 1];
        try items.append(arena, .{ .text = body, .directive = false, .name = definedName(body) });
        i = end + 1;
    }
    return items.items;
}

fn hasWord(s: []const u8, word: []const u8) bool {
    var i: usize = 0;
    while (nextIdent(s, &i)) |id| if (std.mem.eql(u8, id, word)) return true;
    return false;
}

fn skipBalanced(s: []const u8, start: usize, open: u8, close: u8) ?usize {
    if (start >= s.len or s[start] != open) return null;
    var depth: usize = 0;
    var i = start;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (c == '"' or c == '\'') {
            if (c == '\'' and isDigitSeparator(s[0..i], false, if (i + 1 < s.len) s[i + 1] else null)) continue;
            i += 1;
            while (i < s.len and s[i] != c and s[i] != '\n') {
                i += if (s[i] == '\\' and i + 1 < s.len and s[i + 1] != '\n') 2 else 1;
            }
            if (i >= s.len or s[i] != c) return null;
            continue;
        }
        if (c == open) {
            depth += 1;
        } else if (c == close) {
            depth -= 1;
            if (depth == 0) return i + 1;
        }
    }
    return null;
}

fn skipTemplateArgs(s: []const u8, start: usize) ?usize {
    if (start >= s.len or s[start] != '<') return null;
    var angle: usize = 0;
    var parens: usize = 0;
    var i = start;
    while (i < s.len) : (i += 1) {
        switch (s[i]) {
            '"', '\'' => {
                const q = s[i];
                if (q == '\'' and isDigitSeparator(s[0..i], false, if (i + 1 < s.len) s[i + 1] else null)) continue;
                i += 1;
                while (i < s.len and s[i] != q and s[i] != '\n') {
                    i += if (s[i] == '\\' and i + 1 < s.len and s[i + 1] != '\n') 2 else 1;
                }
                if (i >= s.len or s[i] != q) return null;
            },
            '(' => parens += 1,
            ')' => {
                if (parens == 0) return null;
                parens -= 1;
            },
            '<' => if (parens == 0) {
                angle += 1;
            },
            '>' => if (parens == 0) {
                angle -= 1;
                if (angle == 0) return i + 1;
            },
            else => {},
        }
    }
    return null;
}

fn parseRecordName(r: []const u8, start: usize) ?[]const u8 {
    var i = start;
    var name: ?[]const u8 = null;
    while (i < r.len) {
        while (i < r.len and std.ascii.isWhitespace(r[i])) i += 1;
        if (i >= r.len) return null;
        switch (r[i]) {
            '{', ';', ':', '<' => return name,
            '[' => {
                if (i + 1 >= r.len or r[i + 1] != '[') return null;
                i = skipBalanced(r, i, '[', ']') orelse return null;
            },
            else => {
                if (!isIdentStart(r[i])) return null;
                const id_start = i;
                while (i < r.len and isIdentChar(r[i])) i += 1;
                const id = r[id_start..i];
                if (std.mem.eql(u8, id, "alignas") or std.mem.eql(u8, id, "__attribute__") or std.mem.eql(u8, id, "__declspec")) {
                    while (i < r.len and std.ascii.isWhitespace(r[i])) i += 1;
                    i = skipBalanced(r, i, '(', ')') orelse return null;
                    continue;
                }
                if (name != null and std.mem.eql(u8, id, "final")) continue;
                if (name != null) return null;
                name = id;
            },
        }
    }
    return null;
}

/// The name of a struct, a `using` alias or a function definition in `item`; null for anything else, which stays.
fn definedName(item: []const u8) ?[]const u8 {
    if (std.mem.indexOfScalar(u8, item, '#') != null) return null;
    var r = item;
    if (std.mem.startsWith(u8, r, "template")) {
        var k: usize = "template".len;
        while (k < r.len and std.ascii.isWhitespace(r[k])) k += 1;
        k = skipTemplateArgs(r, k) orelse return null;
        r = r[k..];
    }
    var i: usize = 0;
    const first = nextIdent(r, &i) orelse return null;
    if (std.mem.eql(u8, first, "namespace") or std.mem.eql(u8, first, "extern")) return null;
    if (std.mem.eql(u8, first, "struct") or std.mem.eql(u8, first, "class")) {
        const name = parseRecordName(r, i) orelse return null;
        if (std.mem.indexOfScalar(u8, r, '{') != null) {
            const trimmed = std.mem.trimEnd(u8, r, " \t\r\n");
            if (trimmed.len < 2 or trimmed[trimmed.len - 1] != ';') return null;
            const before_semi = std.mem.trimEnd(u8, trimmed[0 .. trimmed.len - 1], " \t\r\n");
            if (before_semi.len == 0 or before_semi[before_semi.len - 1] != '}') return null;
        }
        return name;
    }
    if (std.mem.eql(u8, first, "using")) {
        const alias = nextIdent(r, &i) orelse return null;
        if (std.mem.eql(u8, alias, "namespace")) return null;
        return alias;
    }
    if (r.len == 0 or r[r.len - 1] != '}') return null;
    const first_brace = std.mem.indexOfScalar(u8, r, '{') orelse return null;
    var name: ?[]const u8 = null;
    var open: ?usize = null;
    var pos: usize = 0;
    while (pos < first_brace) {
        const ch = r[pos];
        if (std.ascii.isWhitespace(ch)) {
            pos += 1;
            continue;
        }
        if (ch == '(') {
            open = pos;
            break;
        }
        if (ch == '=') return null;
        if (ch == '<') {
            pos = skipTemplateArgs(r[0..first_brace], pos) orelse return null;
            continue;
        }
        if (ch == '[') {
            if (pos + 1 >= first_brace or r[pos + 1] != '[') return null;
            pos = skipBalanced(r[0..first_brace], pos, '[', ']') orelse return null;
            continue;
        }
        if (std.ascii.isDigit(ch)) {
            while (pos < first_brace and (isIdentChar(r[pos]) or r[pos] == '.' or
                (r[pos] == '\'' and pos + 1 < first_brace and std.ascii.isHex(r[pos + 1]))))
            {
                pos += 1;
            }
            continue;
        }
        if (isIdentStart(ch)) {
            const start = pos;
            while (pos < first_brace and isIdentChar(r[pos])) pos += 1;
            const id = r[start..pos];
            if (std.mem.eql(u8, id, "operator") or std.mem.eql(u8, id, "namespace") or std.mem.eql(u8, id, "extern")) return null;
            if (std.mem.eql(u8, id, "__attribute__") or std.mem.eql(u8, id, "alignas") or std.mem.eql(u8, id, "__declspec")) {
                while (pos < first_brace and std.ascii.isWhitespace(r[pos])) pos += 1;
                pos = skipBalanced(r[0..first_brace], pos, '(', ')') orelse return null;
                continue;
            }
            name = id;
            continue;
        }
        pos += 1;
    }
    const open_pos = open orelse return null;
    const close_after = skipBalanced(r, open_pos, '(', ')') orelse return null;
    const body_brace = std.mem.indexOfScalarPos(u8, r, close_after, '{') orelse return null;
    const tail = std.mem.trim(u8, r[close_after..body_brace], " \t\r\n");
    if (tail.len != 0 and !std.mem.eql(u8, tail, "const")) return null;
    return name;
}

fn expectShaken(header: []const u8, source: []const u8, want: []const u8) !void {
    const got = try shake(std.testing.allocator, header, source);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings(want, got);
}

test "metal shake drops a helper nothing refers to and keeps one the source calls" {
    try expectShaken("static inline uint a(uint x){return x;}static inline uint b(uint x){return x;}", "out[0]=a(1u);", "static inline uint a(uint x){return x;}\n");
}

test "metal shake follows a kept helper to the helpers it calls, in either order" {
    try expectShaken("static inline uint c(uint x){return x;}static inline uint b(uint x){return c(x);}static inline uint a(uint x){return 0u;}", "y=b(1u);", "static inline uint c(uint x){return x;}static inline uint b(uint x){return c(x);}\n");
}

test "metal shake keeps every definition of a name: overloads, specializations and the primary template" {
    const header = "template<bool W> struct T{using type = uint;};template<> struct T<true>{using type = ulong;};static inline uint f(uint v){return v;}static inline uint f(ulong v){return uint(v);}struct Dead{uint v;};";
    try expectShaken(header, "T<true>::type v = f(1u);", "template<bool W> struct T{using type = uint;};template<> struct T<true>{using type = ulong;};static inline uint f(uint v){return v;}static inline uint f(ulong v){return uint(v);}\n");
}

test "metal shake keeps directives, everything it cannot read and what a macro names" {
    const header = "#define CALL(x) helper(x)\nstatic_assert(1 == 1, \"ok\");using namespace metal;constant uint table[2]={1u,2u};static inline uint helper(uint x){return x;}static inline uint unused(uint x){return x;}";
    try expectShaken(header, "y=CALL(1u);", "#define CALL(x) helper(x)\nstatic_assert(1 == 1, \"ok\");using namespace metal;constant uint table[2]={1u,2u};static inline uint helper(uint x){return x;}\n");
}

test "metal shake keeps an alias and a default argument's names" {
    try expectShaken("template<uint N> using bits = typename lane<N>::type;template<uint N> struct lane{using type = uint;};struct dead{uint v;};", "bits<2u> v;", "template<uint N> using bits = typename lane<N>::type;template<uint N> struct lane{using type = uint;};\n");
}

test "metal shake leaves a header whose braces do not balance, or that pastes tokens, as it is" {
    try expectShaken("#if A\nstatic inline uint a(uint x){\n#else\nstatic inline uint a(uint x){{\n#endif\nreturn x;}", "y=1;", "#if A\nstatic inline uint a(uint x){\n#else\nstatic inline uint a(uint x){{\n#endif\nreturn x;}");
    try expectShaken("#define P(a) f_##a\nstatic inline uint f_1(uint x){return x;}", "y=P(1);", "#define P(a) f_##a\nstatic inline uint f_1(uint x){return x;}");
}

test "metal shake drops nothing from a header with nothing to drop and returns an empty one empty" {
    try expectShaken("", "y=1;", "");
}

test "metal minify treats char literals after keywords and prefixes as literals, not digit separators" {
    try expectMinified("char f(){return '+'; // plus\n}\nint x = 1;", "char f(){return '+';}int x=1;\n");
    try expectMinified("char g(){return '\"'; // quote\n}\nint y = 2;", "char g(){return '\"';}int y=2;\n");
    try expectMinified("char a = L'x'; // wide\nchar b = u8'a'; // utf8\nchar c = u'b'; char d = U'c';", "char a=L'x';char b=u8'a';char c=u'b';char d=U'c';\n");
    try expectMinified("uint a = 1'000; uint b = 0x1'000; uint c = 0b1010'0101; // sep\n", "uint a=1'000;uint b=0x1'000;uint c=0b1010'0101;\n");
    try expectMinified("uint d = 0x1'E - 1u;", "uint d=0x1'E -1u;\n");
    const once = try minify(std.testing.allocator, "char f(){return '+';}char b=u8'a';uint n=1'000;");
    defer std.testing.allocator.free(once);
    try expectMinified(once, once);
}

test "metal shake handles C++14 digit separators without merging adjacent helpers" {
    try expectShaken(
        "static inline uint dead(){return 1'000u;}static inline uint live(){return 2'000u;}",
        "out[0]=live();",
        "static inline uint live(){return 2'000u;}\n",
    );
    try expectShaken(
        "static inline uint dead(){return 0x1'000u;}static inline uint live(){return 0b1010'0101u;}",
        "out[0]=live();",
        "static inline uint live(){return 0b1010'0101u;}\n",
    );
}

test "metal shake keeps explicit function template specializations" {
    const h1 = "template<bool B>static inline uint f(uint x){return x;}template<>static inline uint f<true>(uint x){return x+1u;}static inline uint dead(uint x){return x;}";
    try expectShaken(
        h1,
        "out[0]=f<1>(1u);",
        "template<bool B>static inline uint f(uint x){return x;}template<>static inline uint f<true>(uint x){return x+1u;}\n",
    );
    const h2 = "template<typename T>static inline int bias(int x){return x;}template<>static inline int bias<int>(int x){return x+2;}";
    try expectShaken(
        h2,
        "out[0]=bias<MyInt>(1);",
        "template<typename T>static inline int bias(int x){return x;}template<>static inline int bias<int>(int x){return x+2;}\n",
    );
    const h3 = "template<typename T>static inline int g(int x){return x;}template<>static inline int g<A<B>>(int x){return x+3;}static inline int unused(int x){return x;}";
    try expectShaken(
        h3,
        "out[0]=g<X>(1);",
        "template<typename T>static inline int g(int x){return x;}template<>static inline int g<A<B>>(int x){return x+3;}\n",
    );
}

test "metal shake parses aligned and attributed struct and class names" {
    try expectShaken(
        "struct alignas(16) Foo{float4 v;};struct alignas(16) Dead{float4 v;};",
        "Foo x;",
        "struct alignas(16) Foo{float4 v;};\n",
    );
    try expectShaken(
        "struct __attribute__((aligned(16))) Bar{float4 v;};struct [[maybe_unused]] Baz final{int v;};struct Dead{int v;};",
        "Bar a;Baz b;",
        "struct __attribute__((aligned(16))) Bar{float4 v;};struct [[maybe_unused]] Baz final{int v;};\n",
    );
    try expectShaken(
        "struct alignas(16){float4 v;}g;struct Dead{int v;};",
        "out[0]=g.v.x;",
        "struct alignas(16){float4 v;}g;\n",
    );
}

test "metal shake preserves namespace and extern blocks instead of naming them after their first member" {
    try expectShaken(
        "namespace detail{static inline uint dead(uint x){return x;}static inline uint live(uint x){return x+1u;}}static inline uint unused(uint x){return x;}",
        "out[0]=detail::live(1u);",
        "namespace detail{static inline uint dead(uint x){return x;}static inline uint live(uint x){return x+1u;}}\n",
    );
    try expectShaken(
        "inline namespace detail{static inline uint dead(uint x){return x;}static inline uint live(uint x){return x+1u;}}static inline uint unused(uint x){return x;}",
        "out[0]=live(1u);",
        "inline namespace detail{static inline uint dead(uint x){return x;}static inline uint live(uint x){return x+1u;}}\n",
    );
    try expectShaken(
        "extern \"C\"{static inline uint dead(uint x){return x;}static inline uint live(uint x){return x+1u;}}static inline uint unused(uint x){return x;}",
        "out[0]=live(1u);",
        "extern \"C\"{static inline uint dead(uint x){return x;}static inline uint live(uint x){return x+1u;}}\n",
    );
}

test "metal shake keeps the whole header when kernel source or multiline header macro uses ## token pasting" {
    const header = "static inline uint lane_1(uint x){return x;}static inline uint lane_2(uint x){return x+1u;}";
    try expectShaken(
        header,
        "#define CALL(n) lane_##n(1u)\nout[0]=CALL(1);",
        header,
    );
    try expectShaken(
        header,
        "#define CALL(n) \\\n  lane_##n(1u)\nout[0]=CALL(1);",
        header,
    );
    const ml_header = "#define CALL(n) \\\n  lane_##n(1u)\nstatic inline uint lane_1(uint x){return x;}";
    try expectShaken(
        ml_header,
        "out[0]=CALL(1);",
        ml_header,
    );
}
