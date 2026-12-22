//! Output script suppression (`--ban-script` / `server.ban_script`): identifies vocabulary token IDs
//! belonging to a banned writing script so `sampler.installSuppressMask` masks them out of sampling
//! without altering input tokenization. Pure MLX-free host leaf (Rank 1 in `src/text/`).
const std = @import("std");
const utf8_seq = @import("utf8_seq.zig");

/// Configurable output script suppression mode (`off` = disabled, `cjk` = CJK ideographs, Kana,
/// Bopomofo, CJK punctuation/radicals/compatibility forms, and fullwidth ASCII/CJK punctuation).
pub const Script = enum(u8) {
    off = 0,
    cjk = 1,

    pub const choices = [_][]const u8{ "off", "cjk" };

    pub fn parse(raw: []const u8) ?Script {
        if (std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "cjk")) return .cjk;
        return null;
    }

    pub fn wireName(self: Script) []const u8 {
        return @tagName(self);
    }

    pub fn active(self: Script) bool {
        return self != .off;
    }
};

/// True when decoded token bytes belong to `script` (including incomplete split-BPE byte fragments).
pub fn matches(script: Script, bytes: []const u8) bool {
    return switch (script) {
        .off => false,
        .cjk => matchesCjk(bytes),
    };
}

fn isHangulInE3(cp: u21) bool {
    return (cp >= 0x3130 and cp <= 0x318F) or // Hangul Compatibility Jamo (ㅋㅋ, ㅎㅎ, ㅠㅠ)
        (cp >= 0x3200 and cp <= 0x321E) or // Parenthesized Hangul
        (cp >= 0x3260 and cp <= 0x327F); // Circled Hangul + Korean Standard Symbol
}

fn matchesCjk(bytes: []const u8) bool {
    var i: usize = 0;
    while (i < bytes.len) {
        const b0 = bytes[i];
        if (b0 < 0x80) {
            i += 1;
            continue;
        }
        // Lead bytes 0xE4..0xE9 exclusively encode U+4000..U+9FFF (CJK Ext A, Yijing,
        // CJK Unified Ideographs); checking raw bytes closes split-token BPE escapes.
        if (b0 >= 0xE4 and b0 <= 0xE9) return true;
        // 0xE3 encodes U+3000..U+3FFF (CJK punctuation, Kana, Bopomofo, Kanbun, strokes,
        // compatibility, Ext A) EXCEPT Korean Hangul Compatibility Jamo (U+3130..U+318F) and
        // parenthesized/circled Hangul (U+3200..U+321E, U+3260..U+327F). For incomplete 0xE3
        // fragments, ban lone 0xE3 and 2-byte prefixes except 0xE3 0x85 (100% Hangul U+3140..U+317F).
        if (b0 == 0xE3) {
            const seq = utf8_seq.utf8Next(bytes, i);
            if (seq.valid) {
                if (utf8_seq.decode(bytes[i..seq.end])) |cp| {
                    if (!isHangulInE3(cp)) return true;
                }
                i = seq.end;
                continue;
            }
            if (i + 1 < bytes.len and bytes[i + 1] == 0x85) {
                i += 2;
                continue;
            }
            return true;
        }
        // 0xEF prefix for U+F900..U+FAFF (CJK Compat), U+FF00..U+FF7F (fullwidth ASCII/CJK punct +
        // halfwidth CJK punct/Katakana), and U+FF80..U+FF9F (halfwidth Katakana), closing 2-byte
        // split prefixes while keeping Halfwidth Hangul (U+FFA0..U+FFBF), U+FE0F, U+FEFF, and U+FFFD intact.
        if (b0 == 0xEF and i + 1 < bytes.len) {
            const b1 = bytes[i + 1];
            if (b1 >= 0xA4 and b1 <= 0xAB) return true;
            if (b1 == 0xBC or b1 == 0xBD) return true;
            if (b1 == 0xBE and (i + 2 >= bytes.len or bytes[i + 2] <= 0x9F)) return true;
        }
        // Planes 2-3 (U+20000..U+3FFFF: CJK Ext B-I & Compat Supplement) start with 0xF0 0xA0..0xBF,
        // disjoint from Plane-1 Emojis (0xF0 0x90..0x9F).
        if (b0 == 0xF0 and i + 1 < bytes.len) {
            const b1 = bytes[i + 1];
            if (b1 >= 0xA0 and b1 <= 0xBF) return true;
        }
        // Narrow CJK blocks inside shared 3-byte bands (0xE2 and 0xEF 0xB8..0xB9): complete codepoints only.
        const seq = utf8_seq.utf8Next(bytes, i);
        if (seq.valid) {
            if (utf8_seq.decode(bytes[i..seq.end])) |cp| {
                if ((cp >= 0x2E80 and cp <= 0x2FFF) or
                    (cp >= 0xFE10 and cp <= 0xFE1F) or
                    (cp >= 0xFE30 and cp <= 0xFE6F))
                {
                    return true;
                }
            }
            i = seq.end;
        } else {
            i += 1;
        }
    }
    return false;
}

/// Collects sorted regular-vocab token IDs whose decoded bytes match `script`, exempting all
/// added/special tokens (`tok.isAddedId`) and explicit `exempt_ids` (e.g. EOS/stop tokens).
pub fn collectIds(
    allocator: std.mem.Allocator,
    tok: anytype,
    script: Script,
    exempt_ids: []const u32,
) ![]u32 {
    if (!script.active()) return allocator.alloc(u32, 0);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(allocator);

    if (comptime @hasField(@TypeOf(tok.*), "tekken")) {
        if (tok.tekken) |*tk| {
            for (tk.control.len..tk.tokens.len) |i| {
                const id: u32 = @intCast(i);
                if (std.mem.indexOfScalar(u32, exempt_ids, id) != null) continue;
                if (matches(script, tk.tokens[i])) {
                    try out.append(allocator, id);
                }
            }
            return out.toOwnedSlice(allocator);
        }
    }

    var it = tok.id_to_token.keyIterator();
    while (it.next()) |id_ptr| {
        const id = id_ptr.*;
        if (tok.isAddedId(id)) continue;
        if (std.mem.indexOfScalar(u32, exempt_ids, id) != null) continue;
        scratch.clearRetainingCapacity();
        try tok.decodeAppend(allocator, id, &scratch);
        if (matches(script, scratch.items)) {
            try out.append(allocator, id);
        }
    }
    std.mem.sortUnstable(u32, out.items, {}, std.sort.asc(u32));
    return out.toOwnedSlice(allocator);
}

const testing = std.testing;

test "script ban: Script.parse accepts off and cjk and rejects unknown values" {
    try testing.expectEqual(@as(?Script, .off), Script.parse("off"));
    try testing.expectEqual(@as(?Script, .cjk), Script.parse("cjk"));
    try testing.expectEqual(@as(?Script, null), Script.parse(""));
    try testing.expectEqual(@as(?Script, null), Script.parse("CJK"));
    try testing.expectEqual(@as(?Script, null), Script.parse("latin"));
    try testing.expect(!Script.off.active());
    try testing.expect(Script.cjk.active());
    try testing.expectEqualStrings("off", Script.off.wireName());
    try testing.expectEqualStrings("cjk", Script.cjk.wireName());
}

test "script ban: cjk matches Han, Kana, Bopomofo, CJK/fullwidth punctuation, Ext B, and split BPE fragments" {
    const banned = [_][]const u8{
        "中", // U+4E2D CJK Unified Ideograph
        "hello世界", // mixed ASCII + CJK
        "㐀", // U+3400 CJK Ext A
        "あ", // U+3042 Hiragana
        "ア", // U+30A2 Katakana
        "ㄅ", // U+3105 Bopomofo
        "。", // U+3002 Ideographic full stop
        "、", // U+3001 Ideographic comma
        "「quote」", // U+300C/U+300D corner brackets
        "⺁", // U+2E81 CJK Radicals Supplement
        "⼀", // U+2F00 Kangxi Radical
        "㆐", // U+3190 Kanbun
        "㇀", // U+31C0 CJK Strokes
        "ㇰ", // U+31F0 Katakana Phonetic Extensions
        "㈠", // U+3220 Parenthesized Ideograph
        "㌀", // U+3300 CJK Compatibility
        "︐", // U+FE10 Vertical Form
        "︰", // U+FE30 CJK Compatibility Form
        "﹐", // U+FE50 Small Form Variant
        "豈", // U+F900 CJK Compatibility Ideograph
        "，", // U+FF0C fullwidth comma
        "：", // U+FF1A fullwidth colon
        "Ａ", // U+FF21 fullwidth Latin A
        "～", // U+FF5E fullwidth tilde
        "｡｢｣､", // U+FF61..U+FF64 halfwidth CJK punctuation
        "ｱｲｳ", // U+FF71..U+FF73 halfwidth Katakana (b1 == 0xBD)
        "ﾀﾁﾂﾟ", // U+FF80..U+FF9F halfwidth Katakana (b1 == 0xBE)
        "𠀀", // U+20000 CJK Ext B
        "\xE3", // 1-byte split BPE lead for U+3000..U+3FFF
        "\xE3\x81", // 2-byte split BPE prefix for Hiragana
        "\xE3\x84", // 2-byte split BPE prefix for Bopomofo/U+3100..U+313F
        "\xE4", // 1-byte split BPE lead for U+4000..U+4FFF
        "\xE6\x98", // 2-byte split BPE prefix
        "\x80\xE6\x98", // trailing continuation + split CJK prefix
        "\xEF\xA4", // 2-byte split prefix for U+F900..
        "\xEF\xBC", // 2-byte split prefix for U+FF00..U+FF3F
        "\xEF\xBD", // 2-byte split prefix for U+FF40..U+FF7F
        "\xEF\xBE", // 2-byte split prefix for U+FF80..U+FF9F
        "\xF0\xA0", // 2-byte split prefix for U+20000..
        "ㅋㅋ中", // Hangul Compatibility Jamo followed by CJK must still match
    };
    for (banned) |sample| {
        try testing.expect(matches(.cjk, sample));
        try testing.expect(!matches(.off, sample));
    }
}

test "script ban: cjk preserves ASCII, Latin, Cyrillic, Greek, Arabic, math/arrows/currency, emojis, and VS-16/BOM/FFFD" {
    const kept = [_][]const u8{
        "",
        "hello world 123 !@#$%^&*()\n\t",
        "café naïve résumé über",
        "Привет, ёлка! «цитата» — тире",
        "α × β ≤ ∞ → ∑ ∆ π",
        "₽ € £ ¥ $",
        "مرحبا שלום",
        "✅ ⚠️ 🚀 🔥",
        "\u{FE0F}", // Emoji Variation Selector-16 (0xEF 0xB8 0x8F)
        "\u{FEFF}", // BOM (0xEF 0xBB 0xBF)
        "\u{FFFD}", // Replacement character (0xEF 0xBF 0xBD)
        "\xEF", // lone 0xEF must not break VS-16 / BOM split fallback
        "\xF0\x9F", // 2-byte emoji prefix
        "\x80\xBF", // pure continuation bytes
        "한국어", // Hangul syllables (U+AC00..U+D7AF)
        "ㅋㅋ", // Hangul Compatibility Jamo (U+314B)
        "ㅎㅎ", // Hangul Compatibility Jamo (U+314E)
        "ㅠㅠ", // Hangul Compatibility Jamo (U+3160)
        "ㄱㅏㆎ", // Hangul Compatibility Jamo range bounds (U+3131..U+318E)
        "\xE3\x85", // 2-byte split prefix for 100%-Hangul U+3140..U+317F
        "㈀㉠", // Parenthesized / Circled Hangul (U+3200, U+3260)
        "ﾠﾡ", // Halfwidth Hangul Filler / Jamo (U+FFA0..U+FFBE)
        "\u{FE20}", // Combining Half Mark (between Vertical Forms and CJK Compat Forms)
    };
    for (kept) |sample| {
        try testing.expect(!matches(.cjk, sample));
    }
}

test "script ban: collectIds skips added tokens and exempt EOS IDs and returns sorted IDs" {
    const FakeTok = struct {
        id_to_token: std.AutoHashMap(u32, []const u8),
        added: u32,
        pub fn isAddedId(self: *const @This(), id: u32) bool {
            return id == self.added;
        }
        pub fn decodeAppend(self: *const @This(), allocator: std.mem.Allocator, id: u32, out: *std.ArrayList(u8)) !void {
            if (self.id_to_token.get(id)) |s| try out.appendSlice(allocator, s);
        }
    };
    var tok: FakeTok = .{
        .id_to_token = std.AutoHashMap(u32, []const u8).init(testing.allocator),
        .added = 50,
    };
    defer tok.id_to_token.deinit();
    try tok.id_to_token.put(1, "hello");
    try tok.id_to_token.put(20, "中文");
    try tok.id_to_token.put(5, "，");
    try tok.id_to_token.put(9, "\xE6\x98");
    try tok.id_to_token.put(50, "特殊中文"); // added token: must be exempt
    try tok.id_to_token.put(60, "停"); // EOS token: must be exempt
    try tok.id_to_token.put(7, "Привет");

    const off_ids = try collectIds(testing.allocator, &tok, .off, &.{60});
    defer testing.allocator.free(off_ids);
    try testing.expectEqual(@as(usize, 0), off_ids.len);

    const cjk_ids = try collectIds(testing.allocator, &tok, .cjk, &.{60});
    defer testing.allocator.free(cjk_ids);
    try testing.expectEqualSlices(u32, &.{ 5, 9, 20 }, cjk_ids);
}
