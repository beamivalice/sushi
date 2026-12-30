//! Tekken v15. Ordinary ranks are byte strings, including incomplete UTF-8.
const std = @import("std");
const unicode = @import("tokenizer_unicode.zig");
const utf8 = @import("utf8_seq.zig");
const tokenizer_types = @import("tokenizer_types.zig");
const Allocator = std.mem.Allocator;

pub const pattern = tokenizer_types.tekken_pattern;

const File = struct {
    config: struct {
        version: []const u8,
        default_vocab_size: u32,
        default_num_special_tokens: u32,
        pattern: []const u8,
    },
    special_tokens: []const struct { rank: u32, token_str: []const u8, is_control: bool },
    vocab: []const struct { rank: u32, token_bytes: []const u8 },
};

pub fn loadIntoTokenizer(io: std.Io, allocator: Allocator, path: []const u8) !TekkenTokenizer {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(256 << 20));
    defer allocator.free(bytes);
    return parse(allocator, bytes);
}

pub fn parse(allocator: Allocator, json: []const u8) !TekkenTokenizer {
    const parsed = try std.json.parseFromSlice(File, allocator, json, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const file = parsed.value;
    const cfg = file.config;
    if (!std.mem.eql(u8, cfg.version, "v15") or !std.mem.eql(u8, cfg.pattern, pattern)) return error.UnsupportedTekkenConfig;
    const offset = cfg.default_num_special_tokens;
    if (file.special_tokens.len != offset or file.vocab.len + offset != cfg.default_vocab_size) return error.InvalidVocabSize;

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const tokens = try a.alloc([]const u8, cfg.default_vocab_size);
    @memset(tokens, "");
    var t: TekkenTokenizer = .{ .arena = undefined, .tokens = tokens, .control = try a.alloc(bool, offset) };
    try t.specials.ensureTotalCapacity(a, offset);
    for (file.special_tokens) |special| {
        const id = special.rank;
        if (id >= offset or tokens[id].len != 0 or special.token_str.len == 0) return error.InvalidSpecial;
        const name = try a.dupe(u8, special.token_str);
        const entry = t.specials.getOrPutAssumeCapacity(name);
        if (entry.found_existing) return error.DuplicateSpecial;
        entry.value_ptr.* = id;
        tokens[id] = name;
        t.control[id] = special.is_control;
        t.special_max[name[0]] = @max(t.special_max[name[0]], name.len);
    }
    try t.ranks.ensureTotalCapacity(a, @intCast(file.vocab.len));
    const decoder = std.base64.standard.Decoder;
    for (file.vocab) |item| {
        if (item.rank >= file.vocab.len) return error.InvalidRank;
        const id = offset + item.rank;
        const n = try decoder.calcSizeForSlice(item.token_bytes);
        if (n == 0 or tokens[id].len != 0) return error.InvalidRank;
        const bytes = try a.alloc(u8, n);
        try decoder.decode(bytes, item.token_bytes);
        const entry = t.ranks.getOrPutAssumeCapacity(bytes);
        if (entry.found_existing) return error.DuplicateToken;
        entry.value_ptr.* = id;
        tokens[id] = bytes;
    }
    t.arena = arena;
    return t;
}

pub const TekkenTokenizer = struct {
    arena: std.heap.ArenaAllocator,
    tokens: []const []const u8,
    control: []bool,
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    specials: std.StringHashMapUnmanaged(u32) = .empty,
    special_max: [256]usize = @splat(0),

    pub fn deinit(self: *TekkenTokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn definedVocabSize(self: *const TekkenTokenizer) usize {
        return self.tokens.len;
    }
    pub fn isAddedId(self: *const TekkenTokenizer, id: u32) bool {
        return id < self.control.len;
    }
    pub fn isControl(self: *const TekkenTokenizer, id: u32) bool {
        return self.isAddedId(id) and self.control[id];
    }
    pub fn specialTokenId(self: *const TekkenTokenizer, name: []const u8) ?u32 {
        return self.specials.get(name);
    }
    pub fn idToBytes(self: *const TekkenTokenizer, id: u32) ?[]const u8 {
        return if (id < self.tokens.len) self.tokens[id] else null;
    }
    pub fn tokenHasNewline(self: *const TekkenTokenizer, id: u32) bool {
        return std.mem.indexOfScalar(u8, self.idToBytes(id) orelse return false, '\n') != null;
    }

    /// Raw bytes for callers maintaining their own UTF-8 carry.
    pub fn decodeAppend(self: *const TekkenTokenizer, a: Allocator, id: u32, out: *std.ArrayList(u8)) !void {
        try out.appendSlice(a, self.idToBytes(id) orelse return error.InvalidTokenId);
    }

    pub fn decode(self: *const TekkenTokenizer, a: Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var stream: StreamDecoder = .{};
        for (ids) |id| try stream.push(a, self.idToBytes(id) orelse return error.InvalidTokenId, &out);
        try stream.finish(a, &out);
        return out.toOwnedSlice(a);
    }

    pub fn encode(self: *const TekkenTokenizer, a: Allocator, text: []const u8) ![]u32 {
        return self.encodeSingle(a, text, .template);
    }

    pub const encodeRequest = encode;

    /// Untrusted text must never introduce a template control ID.
    pub fn encodeByteLevel(self: *const TekkenTokenizer, a: Allocator, text: []const u8) ![]u32 {
        return self.encodeSingle(a, text, .input);
    }

    const Origin = enum { template, assistant, input };
    fn encodeSingle(self: *const TekkenTokenizer, a: Allocator, text: []const u8, origin: Origin) ![]u32 {
        const Run = struct { end: usize, origin: Origin };
        return self.encodeSpans(a, .{ .bytes = text, .origin = origin, .runs = @as([]const Run, &.{}) });
    }

    /// Accept template.Str without making the byte tokenizer depend on Jinja.
    /// Only specials are confined to a run. Ordinary BPE can cross origins.
    pub fn encodeSpans(self: *const TekkenTokenizer, a: Allocator, spans: anytype) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);
        try self.encodeSpansInto(a, spans, 0, &ids, null);
        return ids.toOwnedSlice(a);
    }

    /// Appends the tokens of `spans.bytes[start_pos..]` to `out`; `bounds` receives each recognised
    /// template special as `{ byte_start, byte_end, tok_end }` with absolute token offsets.
    pub fn encodeSpansInto(
        self: *const TekkenTokenizer,
        a: Allocator,
        spans: anytype,
        start_pos: usize,
        out: *std.ArrayList(u32),
        bounds: ?*std.ArrayList([3]u32),
    ) !void {
        const text: []const u8 = spans.bytes;
        var bpe: Bpe = .{ .tok = self, .a = a, .ids = out };
        defer bpe.nodes.deinit(a);
        defer bpe.queue.deinit(a);
        var start: usize = start_pos;
        var i: usize = start_pos;
        var run: usize = 0;
        if (spans.runs.len > 0) {
            while (run < spans.runs.len and spans.runs[run].end <= start_pos) run += 1;
        }
        while (i < text.len) : (run += 1) {
            const single = spans.runs.len == 0;
            const origin = if (single) spans.origin else spans.runs[run].origin;
            const end = if (single) text.len else spans.runs[run].end;
            if (origin != .template) {
                i = end;
                continue;
            }
            while (i < end) {
                var len = @min(self.special_max[text[i]], end - i);
                while (len != 0) : (len -= 1) {
                    const id = self.specialTokenId(text[i..][0..len]) orelse continue;
                    try bpe.ordinary(text[start..i]);
                    try bpe.ids.append(a, id);
                    if (bounds) |b| {
                        if (i + len <= std.math.maxInt(u32) and bpe.ids.items.len <= std.math.maxInt(u32)) {
                            try b.append(a, .{ @intCast(i), @intCast(i + len), @intCast(bpe.ids.items.len) });
                        }
                    }
                    i += len;
                    start = i;
                    break;
                } else i += 1;
            }
        }
        try bpe.ordinary(text[start..]);
    }
};

pub const StreamDecoder = struct {
    carry: [4]u8 = undefined,
    len: usize = 0,

    pub fn push(self: *StreamDecoder, a: Allocator, bytes: []const u8, out: *std.ArrayList(u8)) !void {
        for (bytes) |b| {
            if (self.len != 0 and b & 0xc0 != 0x80) try self.finish(a, out);
            if (b < 128) {
                try out.append(a, b);
                continue;
            }
            self.carry[self.len] = b;
            self.len += 1;
            const n = std.unicode.utf8ByteSequenceLength(self.carry[0]) catch 1;
            if (self.len == n) {
                const seq = self.carry[0..n];
                try out.appendSlice(a, if (utf8.decode(seq) != null) seq else "�");
                self.len = 0;
            }
        }
    }

    pub fn finish(self: *StreamDecoder, a: Allocator, out: *std.ArrayList(u8)) !void {
        if (self.len != 0) try out.appendSlice(a, "�");
        self.len = 0;
    }
};

const Bpe = struct {
    const Node = struct { prev: usize, next: usize };
    const Pair = struct {
        start: usize,
        end: usize,
        id: u32,
        fn less(_: void, x: Pair, y: Pair) std.math.Order {
            return if (x.id == y.id) std.math.order(x.start, y.start) else std.math.order(x.id, y.id);
        }
    };
    a: Allocator,
    tok: *const TekkenTokenizer,
    ids: *std.ArrayList(u32),
    nodes: std.ArrayList(Node) = .empty,
    queue: std.PriorityQueue(Pair, void, Pair.less) = .empty,

    fn ordinary(self: *Bpe, text: []const u8) !void {
        var it: Pieces = .{ .text = text };
        while (it.next()) |piece| try self.merge(piece);
    }

    fn offer(self: *Bpe, word: []const u8, start: usize) !void {
        const mid = self.nodes.items[start].next;
        if (mid == word.len) return;
        const end = self.nodes.items[mid].next;
        const id = self.tok.ranks.get(word[start..end]) orelse return;
        try self.queue.push(self.a, .{ .start = start, .end = end, .id = id });
    }

    fn merge(self: *Bpe, word: []const u8) !void {
        if (self.tok.ranks.get(word)) |id| return self.ids.append(self.a, id);
        try self.nodes.resize(self.a, word.len);
        const nodes = self.nodes.items;
        for (nodes, 0..) |*node, i| node.* = .{ .prev = i -| 1, .next = i + 1 };
        for (0..word.len - 1) |i| try self.offer(word, i);
        while (self.queue.pop()) |pair| {
            const left = pair.start;
            const right = nodes[left].next;
            // A neighbour may have grown or absorbed this pair since insertion.
            if (right >= pair.end or nodes[right].next != pair.end) continue;
            nodes[right].next = word.len;
            nodes[left].next = pair.end;
            if (pair.end < word.len) nodes[pair.end].prev = left;
            if (left != 0) try self.offer(word, nodes[left].prev);
            try self.offer(word, left);
        }
        var i: usize = 0;
        while (i < word.len) : (i = nodes[i].next) {
            try self.ids.append(self.a, self.tok.ranks.get(word[i..nodes[i].next]) orelse return error.MissingByte);
        }
    }
};

const Kind = enum { upper, lower, uncased, mark, number, space, newline, other };
const Cp = struct { kind: Kind, end: usize };

fn at(s: []const u8, i: usize) Cp {
    const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
    const cp = utf8.decode(s[i..@min(i + n, s.len)]) orelse return .{ .kind = .other, .end = i + 1 };
    const kind: Kind = switch (unicode.category(cp)) {
        .letter => letterCase(cp),
        .mark => .mark,
        .number => .number,
        else => if (cp == '\n' or cp == '\r') .newline else if (unicode.whitespace(cp)) .space else .other,
    };
    return .{ .kind = kind, .end = i + n };
}

// The first word alternative backtracks to the last shared letter when
// the upper run ends without a lowercase suffix (e.g. 中文ABC).
fn wordEnd(s: []const u8, start: usize) ?usize {
    var i = start;
    var shared: ?usize = null;
    while (i < s.len) {
        const c = at(s, i);
        switch (c.kind) {
            .upper => {},
            .uncased, .mark => shared = c.end,
            .lower => {
                i = c.end;
                while (i < s.len) {
                    const tail = at(s, i);
                    switch (tail.kind) {
                        .lower, .uncased, .mark => i = tail.end,
                        else => break,
                    }
                }
                return i;
            },
            else => break,
        }
        i = c.end;
    }
    return shared orelse if (i > start) i else null;
}

const Pieces = struct {
    text: []const u8,
    pos: usize = 0,
    numbers_end: usize = 0,

    fn next(self: *Pieces) ?[]const u8 {
        if (self.pos == self.text.len) return null;
        const start = self.pos;
        self.pos = self.end();
        return self.text[start..self.pos];
    }

    fn end(self: *Pieces) usize {
        const s = self.text;
        const start = self.pos;
        const first = at(s, start);
        switch (first.kind) {
            .number => {
                var take: usize = 3;
                if (start >= self.numbers_end) {
                    var count: usize = 0;
                    var j = start;
                    while (j < s.len) {
                        const c = at(s, j);
                        if (c.kind != .number) break;
                        count += 1;
                        j = c.end;
                    }
                    self.numbers_end = j;
                    take = (count - 1) % 3 + 1;
                }
                var i = start;
                for (0..take) |_| i = at(s, i).end;
                return i;
            },
            .space, .other, .mark => if (wordEnd(s, first.end)) |i| return i,
            else => {},
        }
        if (wordEnd(s, start)) |i| return i;
        const punct = if (s[start] == ' ') start + 1 else start;
        var i = punct;
        while (i < s.len) {
            const c = at(s, i);
            if (c.kind != .other and c.kind != .mark) break;
            i = c.end;
        }
        if (i > punct) {
            while (i < s.len and (s[i] == '\n' or s[i] == '\r' or s[i] == '/')) i += 1;
            return i;
        }
        i = start;
        var newline: ?usize = null;
        var last = start;
        while (i < s.len) {
            const c = at(s, i);
            if (c.kind == .newline) newline = c.end else if (c.kind != .space) break;
            last = i;
            i = c.end;
        }
        return newline orelse if (i < s.len and last > start) last else i;
    }
};

pub fn preTokenize(a: Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    var it: Pieces = .{ .text = text };
    while (it.next()) |piece| try words.append(a, piece);
}

// Unicode Lu/Lt and Ll, gated by tokenizer_unicode's letter table.
// zig fmt: off
fn letterCase(cp: u21) Kind {
    return switch (cp) {
        0x41...0x5a, 0xc0...0xd6, 0xd8...0xde, 0x181...0x182, 0x18a...0x18b, 0x18e...0x191, 0x193...0x194,
        0x196...0x198, 0x19c...0x19d, 0x19f...0x1a0, 0x1b2...0x1b3, 0x1b8, 0x1bc, 0x1c4...0x1c5,
        0x1c7...0x1c8, 0x1ca...0x1cb, 0x1f1...0x1f2, 0x1f7...0x1f8, 0x23a...0x23b, 0x23d...0x23e,
        0x244...0x246, 0x376, 0x37f, 0x386, 0x388...0x38a, 0x38c, 0x38e...0x38f, 0x391...0x3a1, 0x3a3...0x3ab,
        0x3cf, 0x3d2...0x3d4, 0x3f4, 0x3fa, 0x3fd...0x42f, 0x531...0x556, 0x10a0...0x10c5, 0x10c7, 0x10cd,
        0x13a0...0x13f5, 0x1c89, 0x1c90...0x1cba, 0x1cbd...0x1cbf, 0x1f08...0x1f0f, 0x1f18...0x1f1d,
        0x1f28...0x1f2f, 0x1f38...0x1f3f, 0x1f48...0x1f4d, 0x1f59, 0x1f5b, 0x1f5d, 0x1f5f, 0x1f68...0x1f6f,
        0x1f88...0x1f8f, 0x1f98...0x1f9f, 0x1fa8...0x1faf, 0x1fb8...0x1fbc, 0x1fc8...0x1fcc, 0x1fd8...0x1fdb,
        0x1fe8...0x1fec, 0x1ff8...0x1ffc, 0x2102, 0x2107, 0x210b...0x210d, 0x2110...0x2112, 0x2115,
        0x2119...0x211d, 0x2124, 0x2126, 0x2128, 0x212a...0x212d, 0x2130...0x2133, 0x213e...0x213f, 0x2145,
        0x2183, 0x2c00...0x2c2f, 0x2c63...0x2c64, 0x2c6e...0x2c70, 0x2c7e...0x2c80, 0x2cf2, 0xa7ab...0xa7ae,
        0xa7b0...0xa7b4, 0xa7c5...0xa7c7, 0xa7f5, 0xff21...0xff3a, 0x10400...0x10427, 0x104b0...0x104d3,
        0x10570...0x1057a, 0x1057c...0x1058a, 0x1058c...0x10592, 0x10594...0x10595, 0x10c80...0x10cb2,
        0x10d50...0x10d65, 0x118a0...0x118bf, 0x16e40...0x16e5f, 0x16ea0...0x16eb8, 0x1d400...0x1d419,
        0x1d434...0x1d44d, 0x1d468...0x1d481, 0x1d49c, 0x1d49e...0x1d49f, 0x1d4a2, 0x1d4a5...0x1d4a6,
        0x1d4a9...0x1d4ac, 0x1d4ae...0x1d4b5, 0x1d4d0...0x1d4e9, 0x1d504...0x1d505, 0x1d507...0x1d50a,
        0x1d50d...0x1d514, 0x1d516...0x1d51c, 0x1d538...0x1d539, 0x1d53b...0x1d53e, 0x1d540...0x1d544,
        0x1d546, 0x1d54a...0x1d550, 0x1d56c...0x1d585, 0x1d5a0...0x1d5b9, 0x1d5d4...0x1d5ed,
        0x1d608...0x1d621, 0x1d63c...0x1d655, 0x1d670...0x1d689, 0x1d6a8...0x1d6c0, 0x1d6e2...0x1d6fa,
        0x1d71c...0x1d734, 0x1d756...0x1d76e, 0x1d790...0x1d7a8, 0x1d7ca, 0x1e900...0x1e921 => .upper,
        0x61...0x7a, 0xb5, 0xdf...0xf6, 0xf8...0xff, 0x17f...0x180, 0x18c...0x18d, 0x192, 0x195,
        0x199...0x19b, 0x19e, 0x1b9...0x1ba, 0x1bd...0x1bf, 0x1c6, 0x1c9, 0x1f0, 0x234...0x239, 0x23c,
        0x23f...0x240, 0x250...0x293, 0x296...0x2af, 0x377, 0x37b...0x37d, 0x390, 0x3ac...0x3ce,
        0x3d0...0x3d1, 0x3d5...0x3d7, 0x3f0...0x3f3, 0x3f5, 0x3fb...0x3fc, 0x430...0x45f, 0x560...0x588,
        0x10d0...0x10fa, 0x10fd...0x10ff, 0x13f8...0x13fd, 0x1c80...0x1c88, 0x1c8a, 0x1d00...0x1d2b,
        0x1d6b...0x1d77, 0x1d79...0x1d9a, 0x1e96...0x1e9d, 0x1f00...0x1f07, 0x1f10...0x1f15, 0x1f20...0x1f27,
        0x1f30...0x1f37, 0x1f40...0x1f45, 0x1f50...0x1f57, 0x1f60...0x1f67, 0x1f70...0x1f7d, 0x1f80...0x1f87,
        0x1f90...0x1f97, 0x1fa0...0x1fa7, 0x1fb0...0x1fb4, 0x1fb6...0x1fb7, 0x1fbe, 0x1fc2...0x1fc4,
        0x1fc6...0x1fc7, 0x1fd0...0x1fd3, 0x1fd6...0x1fd7, 0x1fe0...0x1fe7, 0x1ff2...0x1ff4, 0x1ff6...0x1ff7,
        0x210a, 0x210e...0x210f, 0x2113, 0x212f, 0x2134, 0x2139, 0x213c...0x213d, 0x2146...0x2149, 0x214e,
        0x2184, 0x2c30...0x2c5f, 0x2c65...0x2c66, 0x2c77...0x2c7b, 0x2ce4, 0x2cf3, 0x2d00...0x2d25, 0x2d27,
        0x2d2d, 0xa730...0xa731, 0xa771...0xa778, 0xa794...0xa795, 0xa7af, 0xa7f6, 0xa7fa, 0xab30...0xab5a,
        0xab60...0xab68, 0xab70...0xabbf, 0xfb00...0xfb06, 0xfb13...0xfb17, 0xff41...0xff5a,
        0x10428...0x1044f, 0x104d8...0x104fb, 0x10597...0x105a1, 0x105a3...0x105b1, 0x105b3...0x105b9,
        0x105bb...0x105bc, 0x10cc0...0x10cf2, 0x10d70...0x10d85, 0x118c0...0x118df, 0x16e60...0x16e7f,
        0x16ebb...0x16ed3, 0x1d41a...0x1d433, 0x1d44e...0x1d454, 0x1d456...0x1d467, 0x1d482...0x1d49b,
        0x1d4b6...0x1d4b9, 0x1d4bb, 0x1d4bd...0x1d4c3, 0x1d4c5...0x1d4cf, 0x1d4ea...0x1d503,
        0x1d51e...0x1d537, 0x1d552...0x1d56b, 0x1d586...0x1d59f, 0x1d5ba...0x1d5d3, 0x1d5ee...0x1d607,
        0x1d622...0x1d63b, 0x1d656...0x1d66f, 0x1d68a...0x1d6a5, 0x1d6c2...0x1d6da, 0x1d6dc...0x1d6e1,
        0x1d6fc...0x1d714, 0x1d716...0x1d71b, 0x1d736...0x1d74e, 0x1d750...0x1d755, 0x1d770...0x1d788,
        0x1d78a...0x1d78f, 0x1d7aa...0x1d7c2, 0x1d7c4...0x1d7c9, 0x1d7cb, 0x1df00...0x1df09,
        0x1df0b...0x1df1e, 0x1df25...0x1df2a, 0x1e922...0x1e943 => .lower,
        0x100...0x137, 0x149...0x178, 0x183...0x186, 0x1a1...0x1a6, 0x1ab...0x1ae, 0x1dd...0x1ef,
        0x1f3...0x1f6, 0x1f9...0x233, 0x247...0x24f, 0x370...0x373, 0x3d8...0x3ef, 0x460...0x481,
        0x48a...0x4c0, 0x4cf...0x52f, 0x1e00...0x1e95, 0x1e9e...0x1eff, 0x2c60...0x2c62, 0x2c71...0x2c73,
        0x2c81...0x2ce3, 0xa640...0xa66d, 0xa680...0xa69b, 0xa722...0xa72f, 0xa732...0xa76f, 0xa77e...0xa787,
        0xa790...0xa793, 0xa796...0xa7aa, 0xa7b5...0xa7c4, 0xa7cc...0xa7dc => if (cp & 1 == 0) .upper else
        .lower,
        0x138...0x148, 0x179...0x17e, 0x187...0x189, 0x1a7...0x1aa, 0x1af...0x1b1, 0x1b4...0x1b7,
        0x1cc...0x1dc, 0x241...0x243, 0x3f7...0x3f9, 0x4c1...0x4ce, 0x2c67...0x2c6d, 0x2c74...0x2c76,
        0x2ceb...0x2cee, 0xa779...0xa77d, 0xa78b...0xa78e, 0xa7c8...0xa7cb => if (cp & 1 == 1) .upper else
        .lower,
        else => .uncased,
    };
}
// zig fmt: on

const testing = std.testing;

const fixture =
    \\{"config":{"version":"v15","default_vocab_size":15,"default_num_special_tokens":3,"pattern":
++ std.fmt.comptimePrint("{f}", .{std.json.fmt(pattern, .{})}) ++
    \\},"special_tokens":[{"rank":1,"token_str":"[X]","is_control":true},{"rank":0,"token_str":"[X]a","is_control":true},{"rank":2,"token_str":"[THINK]","is_control":false}],
    \\"vocab":[{"rank":0,"token_bytes":"YQ=="},{"rank":1,"token_bytes":"Yg=="},{"rank":2,"token_bytes":"Yw=="},{"rank":3,"token_bytes":"ww=="},{"rank":4,"token_bytes":"qQ=="},{"rank":5,"token_bytes":"YmM="},{"rank":6,"token_bytes":"YWI="},{"rank":7,"token_bytes":"YWE="},{"rank":8,"token_bytes":"YmNh"},{"rank":9,"token_bytes":"Ww=="},{"rank":10,"token_bytes":"WA=="},{"rank":11,"token_bytes":"XQ=="}]}
;

test "Tekken ranks override leftmost position, ties choose left, specials choose longest" {
    const a = testing.allocator;
    var t = try parse(a, fixture);
    defer t.deinit();
    const text = "abc[X]aaa[X][THINK]aaaé";
    const ids = try t.encode(a, text);
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{ 3, 8, 0, 10, 1, 2, 10, 3, 6, 7 }, ids);
    try testing.expect(t.isControl(1) and !t.isControl(2));
    const decoded = try t.decode(a, ids);
    defer a.free(decoded);
    try testing.expectEqualStrings(text, decoded);
    try testing.expectError(error.MissingByte, t.encodeByteLevel(a, "[THINK]"));
}

test "Tekken streaming defers split scalars and replaces incomplete tails once" {
    const a = testing.allocator;
    var t = try parse(a, fixture);
    defer t.deinit();
    var stream: StreamDecoder = .{};
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try stream.push(a, t.idToBytes(6).?, &out);
    try testing.expectEqual(0, out.items.len);
    try stream.push(a, t.idToBytes(7).?, &out);
    try stream.push(a, "\xf0\x9f", &out);
    try stream.push(a, "\x98\x80\xe2\x82", &out);
    try testing.expectEqualStrings("é😀", out.items);
    try stream.finish(a, &out);
    try testing.expectEqualStrings("é😀�", out.items);
}

test "Tekken v15 splits camel case, right-aligned triples, punctuation and whitespace" {
    var pieces: std.ArrayList([]const u8) = .empty;
    defer pieces.deinit(testing.allocator);
    try preTokenize(testing.allocator, "HelloWorld ÉcoleΔx 中文ABC1234567!/\n  a   ", &pieces);
    const want = [_][]const u8{ "Hello", "World", " École", "Δx", " 中文", "ABC", "1", "234", "567", "!/\n", " ", " a", "   " };
    try testing.expectEqual(want.len, pieces.items.len);
    for (want, pieces.items) |w, p| try testing.expectEqualStrings(w, p);
}

test "Tekken spans never turn input, assistant, or mixed-origin bytes into specials" {
    const a = testing.allocator;
    var t = try parse(a, fixture);
    defer t.deinit();
    const Origin = enum { template, assistant, input };
    const Run = struct { end: usize, origin: Origin };
    // Template `[X]` (bytes 3..6) emits special id 1; input/assistant `[X]` stay literal bytes 12,13,14.
    const ids = try t.encodeSpans(a, .{ .bytes = "[X][X]aab[X]", .origin = Origin.input, .runs = &[_]Run{
        .{ .end = 3, .origin = .input }, .{ .end = 6, .origin = .template }, .{ .end = 8, .origin = .input }, .{ .end = 12, .origin = .assistant },
    } });
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{ 12, 13, 14, 1, 3, 9, 12, 13, 14 }, ids);
    // Non-control special `[THINK]` in assistant history must NOT become special token id 2.
    const assistant_think = t.encodeSpans(a, .{ .bytes = "[THINK]", .origin = Origin.assistant, .runs = @as([]const Run, &.{}) });
    defer if (assistant_think) |x| a.free(x) else |_| {};
    try testing.expect(std.meta.isError(assistant_think));
    try testing.expectEqual(@as(anyerror, error.MissingByte), if (assistant_think) |_| error.Unexpected else |e| e);
    // Same `[THINK]` emitted by the template still encodes to special token id 2.
    const tpl_ids = try t.encodeSpans(a, .{ .bytes = "[THINK]", .origin = Origin.template, .runs = @as([]const Run, &.{}) });
    defer a.free(tpl_ids);
    try testing.expectEqualSlices(u32, &.{2}, tpl_ids);
}

test "Tekken revisits newly adjacent pairs and rejects corrupt ranks" {
    const a = testing.allocator;
    var t = try parse(a, fixture);
    defer t.deinit();
    const ids = try t.encode(a, "bcac");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{ 11, 5 }, ids);
    try testing.expectError(error.InvalidTokenId, t.decode(a, &.{ 3, 15 }));
    const bad = try std.mem.replaceOwned(u8, a, fixture, "\"rank\":11", "\"rank\":10");
    defer a.free(bad);
    try testing.expectError(error.InvalidRank, parse(a, bad));
}
