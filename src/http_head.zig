//! The one parser of a request head, strict and in one pass (RFC 9112 §2.2, §3, §5). `check` validates the request
//! line and every field line before anything reads them, and the request reader refuses (400) a head it does not
//! pass; every later read of the head (`value`, `hasToken`, `framing`) walks those checked lines with the same field
//! grammar, and the chunk-size and Content-Length digits go through `digits`. No reader has a grammar of its own.
const std = @import("std");

const ows = " \t";

/// The request line: method, target and version, split on single spaces.
pub const RequestLine = struct { method: []const u8 = "", target: []const u8 = "", version: []const u8 = "" };

/// The request line of the bytes that arrived: up to the first CRLF, or all of them when none came (a line over the
/// head limit), so even a refusal knows its route and method. Empty lines before it are skipped (§2.2).
pub fn requestLine(head: []const u8) RequestLine {
    const text = skipEmptyLines(head);
    return splitLine(text[0 .. std.mem.indexOf(u8, text, "\r\n") orelse text.len]);
}

fn splitLine(line: []const u8) RequestLine {
    var words = std.mem.splitScalar(u8, line, ' ');
    return .{ .method = words.next() orelse "", .target = words.next() orelse "", .version = words.next() orelse "" };
}

fn skipEmptyLines(head: []const u8) []const u8 {
    var text = head;
    while (std.mem.startsWith(u8, text, "\r\n")) text = text[2..];
    return text;
}

const tchar_lut: [256]bool = blk: {
    var lut: [256]bool = @splat(false);
    for ('0'..'9' + 1) |c| lut[c] = true;
    for ('A'..'Z' + 1) |c| lut[c] = true;
    for ('a'..'z' + 1) |c| lut[c] = true;
    for ("!#$%&'*+-.^_`|~") |c| lut[c] = true;
    break :blk lut;
};

fn isToken(s: []const u8) bool {
    if (s.len == 0) {
        @branchHint(.unlikely);
        return false;
    }
    const V = @Vector(16, u8);
    var i: usize = 0;
    while (i + 16 <= s.len) : (i += 16) {
        const v: V = s[i..][0..16].*;
        const lower = v | @as(V, @splat(0x20));
        const is_alpha: @Vector(16, u1) = @bitCast((lower -% @as(V, @splat('a'))) < @as(V, @splat(26)));
        const is_digit: @Vector(16, u1) = @bitCast((v -% @as(V, @splat('0'))) < @as(V, @splat(10)));
        const is_dash: @Vector(16, u1) = @bitCast(v == @as(V, @splat('-')));
        const is_under: @Vector(16, u1) = @bitCast(v == @as(V, @splat('_')));
        const common: @Vector(16, bool) = @bitCast(is_alpha | is_digit | is_dash | is_under);
        if (!@reduce(.And, common)) {
            @branchHint(.unlikely);
            for (s[i..][0..16]) |b| if (!tchar_lut[b]) {
                @branchHint(.unlikely);
                return false;
            };
        }
    }
    while (i < s.len) : (i += 1) if (!tchar_lut[s[i]]) {
        @branchHint(.unlikely);
        return false;
    };
    return true;
}

/// A field value's bytes: tab, space, visible ASCII and obs-text; no other control byte.
fn isFieldValue(s: []const u8) bool {
    const V = @Vector(16, u8);
    const sp: V = @splat(0x20);
    const tab: V = @splat('\t');
    const del: V = @splat(0x7f);
    var i: usize = 0;
    while (i + 16 <= s.len) : (i += 16) {
        const v: V = s[i..][0..16].*;
        const lt_sp: @Vector(16, u1) = @bitCast(v < sp);
        const ne_tab: @Vector(16, u1) = @bitCast(v != tab);
        const eq_del: @Vector(16, u1) = @bitCast(v == del);
        const bad: @Vector(16, bool) = @bitCast((lt_sp & ne_tab) | eq_del);
        if (@reduce(.Or, bad)) {
            @branchHint(.unlikely);
            return false;
        }
    }
    while (i < s.len) : (i += 1) {
        const b = s[i];
        if (b != '\t' and (b < 0x20 or b == 0x7f)) {
            @branchHint(.unlikely);
            return false;
        }
    }
    return true;
}

/// Request-target bytes: no space, control byte (<= 0x20), or DEL (0x7f).
fn isTarget(s: []const u8) bool {
    const V = @Vector(16, u8);
    const sp: V = @splat(0x20);
    const del: V = @splat(0x7f);
    var i: usize = 0;
    while (i + 16 <= s.len) : (i += 16) {
        const v: V = s[i..][0..16].*;
        const le_sp: @Vector(16, u1) = @bitCast(v <= sp);
        const eq_del: @Vector(16, u1) = @bitCast(v == del);
        const bad: @Vector(16, bool) = @bitCast(le_sp | eq_del);
        if (@reduce(.Or, bad)) {
            @branchHint(.unlikely);
            return false;
        }
    }
    while (i < s.len) : (i += 1) {
        const b = s[i];
        if (b <= 0x20 or b == 0x7f) {
            @branchHint(.unlikely);
            return false;
        }
    }
    return true;
}

/// True when `head` holds any CR not immediately followed by LF, or any LF not immediately preceded by CR.
fn hasBareCrLf(head: []const u8) bool {
    if (head.len < 17) {
        for (head, 0..) |b, i| switch (b) {
            '\r' => if (i + 1 >= head.len or head[i + 1] != '\n') {
                @branchHint(.unlikely);
                return true;
            },
            '\n' => if (i == 0 or head[i - 1] != '\r') {
                @branchHint(.unlikely);
                return true;
            },
            else => {},
        };
        return false;
    }
    if (head[0] == '\n' or head[head.len - 1] == '\r') {
        @branchHint(.unlikely);
        return true;
    }
    const n = head.len - 1;
    const V = @Vector(16, u8);
    const cr: V = @splat('\r');
    const lf: V = @splat('\n');
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const cur: V = head[i..][0..16].*;
        const nxt: V = head[i + 1 ..][0..16].*;
        if (@reduce(.Or, (cur == cr) != (nxt == lf))) {
            @branchHint(.unlikely);
            return true;
        }
    }
    while (i < n) : (i += 1) {
        if ((head[i] == '\r') != (head[i + 1] == '\n')) {
            @branchHint(.unlikely);
            return true;
        }
    }
    return false;
}

pub const Error = error{
    /// A request line that is not `method SP target SP HTTP/1.x`, a bare CR or LF, a field line folded (obs-fold),
    /// without a colon, with a name that is not a token (whitespace before the colon) or a control byte in its
    /// value, or two Host fields: answered 400 and closed.
    BadHead,
};

/// Checks `head` (through its blank line) whole.
pub fn check(head: []const u8) Error!void {
    if (hasBareCrLf(head)) {
        @branchHint(.unlikely);
        return error.BadHead;
    }
    const text = skipEmptyLines(head);
    const first = text[0 .. std.mem.indexOf(u8, text, "\r\n") orelse text.len];
    const line = splitLine(first);
    if (!isToken(line.method) or line.target.len == 0 or first.len != line.method.len + line.target.len + line.version.len + 2) {
        @branchHint(.unlikely);
        return error.BadHead;
    }
    if (!isTarget(line.target)) {
        @branchHint(.unlikely);
        return error.BadHead;
    }
    if (!std.mem.eql(u8, line.version, "HTTP/1.1") and !std.mem.eql(u8, line.version, "HTTP/1.0")) {
        @branchHint(.unlikely);
        return error.BadHead;
    }
    var hosts: usize = 0;
    var it = fieldLines(head);
    while (try it.next()) |field| {
        if (std.ascii.eqlIgnoreCase(field.name, "host")) hosts += 1;
    }
    if (hosts > 1) {
        @branchHint(.unlikely);
        return error.BadHead;
    }
}

/// One field line: its name, and its value with the optional whitespace trimmed.
pub const FieldLine = struct { name: []const u8, value: []const u8 };

/// The field lines of a head, in order, up to its blank line: the one place a line is split into name and value, so
/// `check`, `value` and `hasToken` share the field grammar by construction.
pub const FieldLines = struct {
    lines: std.mem.SplitIterator(u8, .sequence),

    /// The next field line; `error.BadHead` for a line that is no field line (no colon, a name that is no token,
    /// whitespace or a fold before it, a control byte in its value).
    pub fn next(it: *FieldLines) Error!?FieldLine {
        const line = it.lines.next() orelse return null;
        if (line.len == 0) return null;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse {
            @branchHint(.unlikely);
            return error.BadHead;
        };
        if (!isToken(line[0..colon]) or !isFieldValue(line[colon + 1 ..])) {
            @branchHint(.unlikely);
            return error.BadHead;
        }
        return .{ .name = line[0..colon], .value = std.mem.trim(u8, line[colon + 1 ..], ows) };
    }
};

/// The field lines of `head`, past its request line (a line whose text before its colon is no token); a block of
/// field lines alone starts at its first.
pub fn fieldLines(head: []const u8) FieldLines {
    const text = skipEmptyLines(head);
    var lines = std.mem.splitSequence(u8, text, "\r\n");
    const first = text[0 .. std.mem.indexOf(u8, text, "\r\n") orelse text.len];
    const colon = std.mem.indexOfScalar(u8, first, ':');
    if (colon == null or !isToken(first[0..colon.?])) _ = lines.next();
    return .{ .lines = lines };
}

/// The values of the fields named `name`, in order, of a head `check` passed; a line it would refuse ends them.
pub const Fields = struct {
    lines: FieldLines,
    name: []const u8,

    pub fn next(it: *Fields) ?[]const u8 {
        while (it.lines.next() catch return null) |field| {
            if (std.ascii.eqlIgnoreCase(field.name, it.name)) return field.value;
        }
        return null;
    }
};

pub fn fields(head: []const u8, name: []const u8) Fields {
    return .{ .lines = fieldLines(head), .name = name };
}

/// The first field named `name`.
pub fn value(head: []const u8, name: []const u8) ?[]const u8 {
    var it = fields(head, name);
    return it.next();
}

/// Whether the list field `name`, across all its lines (§5.3), holds `token`.
pub fn hasToken(head: []const u8, name: []const u8, token: []const u8) bool {
    var it = fields(head, name);
    while (it.next()) |v| {
        var items = std.mem.splitScalar(u8, v, ',');
        while (items.next()) |item| if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, item, ows), token)) return true;
    }
    return false;
}

/// `text` as a number in `base` (10 or 16): its digits alone, no sign, no separator; null otherwise or on overflow.
pub fn digits(text: []const u8, base: u8) ?usize {
    if (text.len == 0) return null;
    var n: usize = 0;
    for (text) |b| {
        const d = std.fmt.charToDigit(b, base) catch return null;
        n = std.math.mul(usize, n, base) catch return null;
        n = std.math.add(usize, n, d) catch return null;
    }
    return n;
}

/// Strict decimal TCP port parser (`1..65535`, no leading zero, no sign or underscores).
pub fn parseStrictPort(s: []const u8) ?u16 {
    if (s.len == 0 or s.len > 5 or s[0] == '0') return null;
    const p = digits(s, 10) orelse return null;
    if (p == 0 or p > std.math.maxInt(u16)) return null;
    return @intCast(p);
}

/// How a request's body is framed, read once from its head (RFC 9112 §6.3).
pub const Framing = union(enum) {
    length: usize,
    chunked,
};

pub const FramingError = error{
    /// A Content-Length that is not digits alone, two that differ, two Transfer-Encoding fields, `chunked` named
    /// twice or not last, Transfer-Encoding beside Content-Length or on HTTP/1.0 (RFC 9112 §6.1, §6.3): answered 400
    /// and closed.
    BadFraming,
    /// `chunked` last after a coding the server does not implement (`gzip, chunked`): answered 501.
    UnsupportedCoding,
};

/// The body framing `head` declares: no field is a length of 0.
pub fn framing(head: []const u8) FramingError!Framing {
    var te = fields(head, "transfer-encoding");
    const coding = te.next();
    if (te.next() != null) return error.BadFraming;
    const length = try contentLength(head);
    const c = coding orelse return .{ .length = length orelse 0 };
    // A request carrying both is refused, never framed by one and smuggled by the other.
    if (length != null or std.mem.eql(u8, requestLine(head).version, "HTTP/1.0")) return error.BadFraming;
    var chunked: usize = 0;
    var other = false;
    var last: []const u8 = "";
    var items = std.mem.splitScalar(u8, c, ',');
    while (items.next()) |item| {
        last = std.mem.trim(u8, item, ows);
        if (std.ascii.eqlIgnoreCase(last, "chunked")) chunked += 1 else other = true;
    }
    if (chunked != 1 or !std.ascii.eqlIgnoreCase(last, "chunked")) return error.BadFraming;
    return if (other) error.UnsupportedCoding else .chunked;
}

/// The Content-Length `head` declares, null without one; every field and list item must be the same digits.
fn contentLength(head: []const u8) FramingError!?usize {
    var found: ?usize = null;
    var it = fields(head, "content-length");
    while (it.next()) |v| {
        var items = std.mem.splitScalar(u8, v, ',');
        while (items.next()) |item| {
            const n = digits(std.mem.trim(u8, item, ows), 10) orelse return error.BadFraming;
            if (found) |f| if (f != n) return error.BadFraming;
            found = n;
        }
    }
    return found;
}

test "http_head: a field is found whatever its whitespace and case, by its whole name" {
    const head = "POST /x HTTP/1.1\r\nContent-Length:16\r\nX-Pad:\t a \t\r\nhost: h\r\nContent-Type: t";
    try std.testing.expectEqualStrings("16", value(head, "content-length").?);
    try std.testing.expectEqualStrings("a", value(head, "x-pad").?);
    try std.testing.expectEqualStrings("h", value(head, "Host").?);
    try std.testing.expect(value(head, "content") == null);
}

test "http_head: a head is checked whole: what a field line, a request line and a line end may be" {
    const t = std.testing;
    try check("POST /x HTTP/1.1\r\nContent-Length: 16\r\nX-A: b\r\n\r\n");
    try check("\r\nGET /health HTTP/1.0\r\n\r\n");
    inline for (.{
        "POST /x HTTP/1.1\r\nContent-Length : 16\r\n\r\n",
        "POST /x HTTP/1.1\r\nContent-Length\t: 16\r\n\r\n",
        "POST /x HTTP/1.1\r\nContent-Length: 1\r\n 6\r\n\r\n",
        "POST /x HTTP/1.1\r\nContent-Length: 1\r\n\t6\r\n\r\n",
        "POST /x HTTP/1.1\r\nHost: x\nContent-Length: 16\r\n\r\n",
        "POST /x HTTP/1.1\r\nX-A: b\rc\r\n\r\n",
        "POST /x HTTP/1.1\r\nNo colon here\r\n\r\n",
        "POST /x HTTP/1.1\r\nHost: a\r\nhost: b\r\n\r\n",
        "GET\r\n\r\n",
        "GET  /health HTTP/1.1\r\n\r\n",
        "GET /health HTTP/2\r\n\r\n",
    }) |h| try t.expectError(error.BadHead, check(h));
}

test "http_head: a list field is read across its lines" {
    const head = "GET / HTTP/1.1\r\nConnection: keep-alive\r\nConnection: Upgrade\r\n\r\n";
    try std.testing.expect(hasToken(head, "connection", "upgrade"));
    try std.testing.expect(!hasToken(head, "connection", "close"));
}

test "http_head: digits alone, in base 10 or 16" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, 16), digits("16", 10));
    try t.expectEqual(@as(?usize, 16), digits("10", 16));
    try t.expectEqual(@as(?usize, 0), digits("0", 16));
    inline for (.{ "", "+10", "-0", "+0", "1_0", "0_10", "1 0", "0x10" }) |s| try t.expect(digits(s, 16) == null);
    try t.expect(digits("99999999999999999999999", 10) == null);

    try t.expectEqual(@as(?u16, 80), parseStrictPort("80"));
    try t.expectEqual(@as(?u16, 65535), parseStrictPort("65535"));
    inline for (.{ "", "0", "00", "080", "+80", "8_0", "65536", "999999" }) |s| try t.expect(parseStrictPort(s) == null);
}

test "http_head: the framing a head declares, and the ones refused" {
    const t = std.testing;
    const line = "POST /x HTTP/1.1\r\n";
    try t.expectEqual(Framing{ .length = 0 }, try framing(line));
    inline for (.{ "Content-Length:16", "Content-Length:\t16", "Content-Length: 16\t", "Content-Length: 16\r\nContent-Length: 16", "Content-Length: 16, 16" }) |f|
        try t.expectEqual(Framing{ .length = 16 }, try framing(line ++ f));
    try t.expectEqual(Framing.chunked, try framing(line ++ "Transfer-Encoding: Chunked"));
    inline for (.{ "Content-Length: 1_6", "Content-Length: +16", "Content-Length: ", "Content-Length: 0\r\nContent-Length: 16", "Content-Length: 16, 17", "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked", "Transfer-Encoding: chunked, chunked", "Transfer-Encoding: chunked\r\nContent-Length: 5", "Transfer-Encoding: chunked, gzip", "Transfer-Encoding: gzip" }) |f|
        try t.expectError(error.BadFraming, framing(line ++ f));
    try t.expectError(error.UnsupportedCoding, framing(line ++ "Transfer-Encoding: gzip, chunked"));
    try t.expectError(error.BadFraming, framing("POST /x HTTP/1.0\r\nTransfer-Encoding: chunked"));
}

test "http_head: the request line's method and target, whole or cut short" {
    const l = requestLine("HEAD /v1/models?x=1 HTTP/1.1\r\nHost: h");
    try std.testing.expectEqualStrings("HEAD", l.method);
    try std.testing.expectEqualStrings("/v1/models?x=1", l.target);
    const cut = requestLine("HEAD /health?x=qqqq");
    try std.testing.expectEqualStrings("HEAD", cut.method);
    try std.testing.expectEqualStrings("/health?x=qqqq", cut.target);
}

test "http_head: isFieldValue, isTarget, isToken, hasBareCrLf, and check match scalar reference across lanes and tails" {
    const t = std.testing;
    const Scalar = struct {
        fn isFieldValueRef(s: []const u8) bool {
            for (s) |b| if (b != '\t' and (b < 0x20 or b == 0x7f)) return false;
            return true;
        }
        fn isTargetRef(s: []const u8) bool {
            for (s) |b| if (b <= 0x20 or b == 0x7f) return false;
            return true;
        }
        fn isTokenRef(s: []const u8) bool {
            if (s.len == 0) return false;
            for (s) |b| {
                const ok = std.ascii.isAlphanumeric(b) or std.mem.indexOfScalar(u8, "!#$%&'*+-.^_`|~", b) != null;
                if (!ok) return false;
            }
            return true;
        }
        fn hasBareCrLfRef(head: []const u8) bool {
            for (head, 0..) |b, i| switch (b) {
                '\r' => if (i + 1 >= head.len or head[i + 1] != '\n') return true,
                '\n' => if (i == 0 or head[i - 1] != '\r') return true,
                else => {},
            };
            return false;
        }
    };

    const lengths = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 257 };
    const probe_bytes = [_]u8{ 0x00, 0x08, '\t', '\n', '\r', 0x1f, ' ', '!', ':', 0x7e, 0x7f, 0x80, 0xc3, 0xff };

    // Verify every single byte value 0..255 in both scalar and every vector lane 0..15.
    var lane_buf: [33]u8 = undefined;
    for (0..256) |byte_val| {
        const b: u8 = @intCast(byte_val);
        const one = [_]u8{b};
        try t.expectEqual(Scalar.isFieldValueRef(&one), isFieldValue(&one));
        try t.expectEqual(Scalar.isTargetRef(&one), isTarget(&one));
        try t.expectEqual(Scalar.isTokenRef(&one), isToken(&one));

        // Probe inside a 33-byte buffer at lanes 0..15, lane 31, and tail lane 32.
        const positions = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31, 32 };
        for (positions) |pos| {
            @memset(&lane_buf, 'A');
            lane_buf[pos] = b;
            try t.expectEqual(Scalar.isFieldValueRef(&lane_buf), isFieldValue(&lane_buf));
            try t.expectEqual(Scalar.isTargetRef(&lane_buf), isTarget(&lane_buf));
            try t.expectEqual(Scalar.isTokenRef(&lane_buf), isToken(&lane_buf));
        }
    }

    // Length sweep with valid baseline (including obs-text 0x80..0xFF and '\t' for field values)
    // and injected probes at every lane 0..15, last vector lane, and tail positions.
    var buf: [257]u8 = undefined;
    for (lengths) |len| {
        // 1. isFieldValue: valid high bytes 0x80..0xFF + tab + printable ASCII.
        for (0..len) |i| {
            buf[i] = switch (i % 4) {
                0 => '\t',
                1 => ' ',
                2 => @intCast(0x21 + (i % 94)),
                else => @intCast(0x80 + (i % 128)),
            };
        }
        try t.expect(isFieldValue(buf[0..len]));
        for (probe_bytes) |pb| {
            for (0..len) |pos| {
                // For 257, test lanes 0..16, 30..33, 63..65, and final 17 tail bytes.
                if (len > 64 and pos > 16 and (pos < 30 or pos > 33) and (pos < 63 or pos > 65) and pos + 17 < len) continue;
                const saved = buf[pos];
                buf[pos] = pb;
                try t.expectEqual(Scalar.isFieldValueRef(buf[0..len]), isFieldValue(buf[0..len]));
                buf[pos] = saved;
            }
        }

        // 2. isTarget: valid visible ASCII and high bytes 0x80..0xFF.
        for (0..len) |i| buf[i] = if (i % 5 == 0) @intCast(0x80 + (i % 128)) else @intCast(0x21 + (i % 94));
        try t.expect(isTarget(buf[0..len]));
        for (probe_bytes) |pb| {
            for (0..len) |pos| {
                if (len > 64 and pos > 16 and (pos < 30 or pos > 33) and (pos < 63 or pos > 65) and pos + 17 < len) continue;
                const saved = buf[pos];
                buf[pos] = pb;
                try t.expectEqual(Scalar.isTargetRef(buf[0..len]), isTarget(buf[0..len]));
                buf[pos] = saved;
            }
        }

        // 3. isToken: alphanumeric + '-' + '_', plus rare tchar symbols and invalid bytes.
        for (0..len) |i| buf[i] = if (i % 7 == 0) '-' else if (i % 11 == 0) '_' else @intCast('a' + (i % 26));
        try t.expectEqual(Scalar.isTokenRef(buf[0..len]), isToken(buf[0..len]));
        const token_probes = [_]u8{ 0x00, '\t', '\n', '\r', 0x1f, ' ', '!', '#', '$', '%', '&', '\'', '*', '+', '.', '^', '`', '|', '~', ':', '(', '/', 0x7f, 0x80, 0xff };
        for (token_probes) |pb| {
            for (0..len) |pos| {
                if (len > 64 and pos > 16 and (pos < 30 or pos > 33) and (pos < 63 or pos > 65) and pos + 17 < len) continue;
                const saved = buf[pos];
                buf[pos] = pb;
                try t.expectEqual(Scalar.isTokenRef(buf[0..len]), isToken(buf[0..len]));
                buf[pos] = saved;
            }
        }

        // 4. hasBareCrLf: valid CRLF pairs (including straddling 15->16 and 31->32) and bare CR/LF.
        @memset(buf[0..len], 'x');
        try t.expectEqual(Scalar.hasBareCrLfRef(buf[0..len]), hasBareCrLf(buf[0..len]));
        for (0..len) |pos| {
            if (len > 64 and pos > 17 and (pos < 30 or pos > 33) and pos + 17 < len) continue;
            // Bare CR
            buf[pos] = '\r';
            try t.expectEqual(Scalar.hasBareCrLfRef(buf[0..len]), hasBareCrLf(buf[0..len]));
            // Bare LF
            buf[pos] = '\n';
            try t.expectEqual(Scalar.hasBareCrLfRef(buf[0..len]), hasBareCrLf(buf[0..len]));
            // Valid CRLF pair at (pos, pos+1)
            if (pos + 1 < len) {
                buf[pos] = '\r';
                buf[pos + 1] = '\n';
                try t.expectEqual(Scalar.hasBareCrLfRef(buf[0..len]), hasBareCrLf(buf[0..len]));
                // Reversed LFCR
                buf[pos] = '\n';
                buf[pos + 1] = '\r';
                try t.expectEqual(Scalar.hasBareCrLfRef(buf[0..len]), hasBareCrLf(buf[0..len]));
                // Double CR before LF
                if (pos + 2 < len) {
                    buf[pos] = '\r';
                    buf[pos + 1] = '\r';
                    buf[pos + 2] = '\n';
                    try t.expectEqual(Scalar.hasBareCrLfRef(buf[0..len]), hasBareCrLf(buf[0..len]));
                    buf[pos + 2] = 'x';
                }
                buf[pos + 1] = 'x';
            }
            buf[pos] = 'x';
        }
    }

    // End-to-end check() on realistic long request head with valid tabs/high-bytes and injected bad bytes.
    const a = t.allocator;
    const valid_head =
        "POST /v1/chat/completions?stream=true&session=0123456789abcdef HTTP/1.1\r\n" ++
        "Host: localhost:8080\r\n" ++
        "X-Long-Header-Value-For-Simd: \tabcdefghijklmnopqrstuvwxyz0123456789\x80\xff\t\r\n" ++
        "X-Short: ok\r\n\r\n";
    try check(valid_head);

    const bad_cases = [_][]const u8{
        // Control byte in target at lane 15 of target
        "GET /0123456789abcd\x1f/end HTTP/1.1\r\nHost: h\r\n\r\n",
        // DEL in target at lane 15 of target
        "GET /0123456789abcd\x7f/end HTTP/1.1\r\nHost: h\r\n\r\n",
        // NUL in header value at lane 15 of value
        "GET /ok HTTP/1.1\r\nX-A:0123456789abcde\x00tail\r\n\r\n",
        // DEL in header value at lane 15 of value
        "GET /ok HTTP/1.1\r\nX-A:0123456789abcde\x7ftail\r\n\r\n",
        // Bare LF straddling index 15/16
        "GET /0123456789\n HTTP/1.1\r\nHost: h\r\n\r\n",
        // Bare CR at end
        "GET /ok HTTP/1.1\r\nHost: h\r\n\r",
    };
    for (bad_cases) |bad| {
        try t.expectError(error.BadHead, check(bad));
    }

    // Dynamic check() with valid CRLF crossing index 15->16 and 31->32.
    var dyn: std.ArrayList(u8) = .empty;
    defer dyn.deinit(a);
    try dyn.appendSlice(a, "GET /1234567890 HTTP/1.1\r\n");
    for (0..8) |k| {
        var line_buf: [64]u8 = undefined;
        const line = try std.fmt.bufPrint(&line_buf, "X-Header-{d}: 0123456789abcdef\tvalue-{d}\r\n", .{ k, k });
        try dyn.appendSlice(a, line);
    }
    try dyn.appendSlice(a, "\r\n");
    try check(dyn.items);
}
