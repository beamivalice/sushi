//! Lossless per-row codec for `engram_table.bin`: canonical `<= 12`-bit LSB-first Huffman coding with
//! an L1 4096-entry lookup table per stream, 1-bit uniform-scale flag for MXFP8, BF16 byte-plane split,
//! and raw-row escape when compressed output is not strictly shorter than `w_row + sdim`. Links no MLX.
const std = @import("std");

pub const magic = "SUSHIEG2";
pub const meta_bytes: usize = 560;
pub const block_rows: u32 = 64;
/// Rows behind one set of length bytes; one read of a row reads its whole group.
pub const group_rows: u32 = 16;
pub const groups_per_block: u32 = block_rows / group_rows;
/// `.blocks` record: `u64` block start in `.data`, then the offsets of groups 1..3 within the block,
/// `group_off_bits` bits each, packed into one `u64`.
pub const block_record_bytes: usize = 16;
pub const group_off_bits: u6 = 21;
pub const max_code_bits: u5 = 12;
pub const lut_size: usize = 1 << max_code_bits;
pub const lut_mask: usize = lut_size - 1;

pub const StreamMode = enum(u2) {
    raw = 0,
    const_byte = 1,
    huff12 = 2,
};

pub const Meta = struct {
    rows: u64,
    head_dim: u32,
    /// Scale bytes per row (`head_dim / 32` for MXFP8 `F8_E4M3` + `F8_E8M0`; `0` for `BF16`).
    sdim: u32,
    /// Weight bytes per row (`head_dim` for MXFP8; `2 * head_dim` for `BF16`).
    w_row: u32,
    min_row_bytes: u16,
    /// Bytes per row length in a group's header: `1` (`U8`) or `2` (`U16`).
    len_elem_bytes: u8,
    mode0: StreamMode,
    mode1: StreamMode,
    scale_uniform_flag: bool,
    raw_bytes: u64,
    payload_bytes: u64,
    /// For `.huff12`: code bit lengths `0..12` per byte value; for `.const_byte`: `[0]` holds the byte.
    code_lens_0: [256]u8 = @splat(0),
    code_lens_1: [256]u8 = @splat(0),

    pub fn rawRowBytes(self: *const Meta) u32 {
        return self.w_row + self.sdim;
    }

    pub fn blockCount(rows: u64) u64 {
        return if (rows == 0) 0 else ((rows - 1) / block_rows) + 1;
    }

    pub fn encode(self: *const Meta, out: *[meta_bytes]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], magic);
        std.mem.writeInt(u64, out[8..16], self.rows, .little);
        std.mem.writeInt(u32, out[16..20], self.head_dim, .little);
        std.mem.writeInt(u32, out[20..24], self.sdim, .little);
        std.mem.writeInt(u32, out[24..28], self.w_row, .little);
        std.mem.writeInt(u16, out[28..30], self.min_row_bytes, .little);
        out[30] = self.len_elem_bytes;
        var flags: u8 = @as(u8, @intFromEnum(self.mode0)) | (@as(u8, @intFromEnum(self.mode1)) << 2);
        if (self.scale_uniform_flag) flags |= 1 << 4;
        out[31] = flags;
        std.mem.writeInt(u64, out[32..40], self.raw_bytes, .little);
        std.mem.writeInt(u64, out[40..48], self.payload_bytes, .little);
        @memcpy(out[48..304], &self.code_lens_0);
        @memcpy(out[304..560], &self.code_lens_1);
    }

    pub fn validateGeometry(self: *const Meta) !void {
        if (self.rows == 0) return error.EngramTableSize;
        if (self.head_dim == 0) return error.EngramTableGeometry;
        if (self.sdim == 0) {
            if (self.w_row != (std.math.mul(u32, self.head_dim, 2) catch return error.EngramTableGeometry))
                return error.EngramTableGeometry;
        } else {
            if (self.w_row != self.head_dim or (std.math.mul(u32, self.sdim, 32) catch return error.EngramTableGeometry) != self.head_dim)
                return error.EngramTableGeometry;
        }
        const raw_row = std.math.add(u32, self.w_row, self.sdim) catch return error.EngramTableGeometry;
        if (raw_row > std.math.maxInt(u16)) return error.EngramTableGeometry;
        // A group offset covers up to three groups of raw rows and their length bytes.
        if (@as(u64, block_rows - group_rows) * (@as(u64, raw_row) + 2) >= (1 << group_off_bits)) return error.EngramTableGeometry;
        if (self.min_row_bytes > raw_row) return error.EngramTableHeader;
        if (self.len_elem_bytes != 1 and self.len_elem_bytes != 2) return error.EngramTableHeader;
        const expected_raw = std.math.mul(u64, self.rows, raw_row) catch return error.EngramTableSize;
        if (self.raw_bytes != expected_raw) return error.EngramTableHeader;
        if (self.payload_bytes > self.raw_bytes) return error.EngramTableHeader;
        if (self.scale_uniform_flag and self.sdim == 0) return error.EngramTableHeader;
    }

    pub fn decode(bytes: []const u8) !Meta {
        if (bytes.len != meta_bytes) return error.EngramTableHeader;
        if (!std.mem.eql(u8, bytes[0..8], magic)) return error.EngramTableHeader;
        const rows = std.mem.readInt(u64, bytes[8..16], .little);
        const head_dim = std.mem.readInt(u32, bytes[16..20], .little);
        const sdim = std.mem.readInt(u32, bytes[20..24], .little);
        const w_row = std.mem.readInt(u32, bytes[24..28], .little);
        const min_row_bytes = std.mem.readInt(u16, bytes[28..30], .little);
        const len_elem_bytes = bytes[30];
        const flags = bytes[31];
        const raw_bytes = std.mem.readInt(u64, bytes[32..40], .little);
        const payload_bytes = std.mem.readInt(u64, bytes[40..48], .little);

        if ((flags & 0b1110_0000) != 0) return error.EngramTableHeader;
        const m0_raw: u2 = @truncate(flags & 0x3);
        const m1_raw: u2 = @truncate((flags >> 2) & 0x3);
        if (m0_raw == 3 or m1_raw == 3) return error.EngramTableHeader;
        const mode0: StreamMode = @enumFromInt(m0_raw);
        const mode1: StreamMode = @enumFromInt(m1_raw);
        const scale_uniform_flag = (flags & (1 << 4)) != 0;

        var m: Meta = .{
            .rows = rows,
            .head_dim = head_dim,
            .sdim = sdim,
            .w_row = w_row,
            .min_row_bytes = min_row_bytes,
            .len_elem_bytes = len_elem_bytes,
            .mode0 = mode0,
            .mode1 = mode1,
            .scale_uniform_flag = scale_uniform_flag,
            .raw_bytes = raw_bytes,
            .payload_bytes = payload_bytes,
        };
        try m.validateGeometry();
        @memcpy(&m.code_lens_0, bytes[48..304]);
        @memcpy(&m.code_lens_1, bytes[304..560]);
        try validateStreamCode(m.mode0, &m.code_lens_0);
        try validateStreamCode(m.mode1, &m.code_lens_1);
        return m;
    }
};

pub fn validateStreamCode(mode: StreamMode, code_lens: *const [256]u8) !void {
    switch (mode) {
        .raw => {
            for (code_lens) |l| if (l != 0) return error.EngramTableHeader;
        },
        .const_byte => {
            for (code_lens[1..]) |l| if (l != 0) return error.EngramTableHeader;
        },
        .huff12 => {
            var kraft: u32 = 0;
            var active: u32 = 0;
            for (code_lens) |l| {
                if (l == 0) continue;
                if (l > max_code_bits) return error.EngramTableHeader;
                active += 1;
                kraft += @as(u32, 1) << @intCast(max_code_bits - l);
            }
            if (active < 2 or kraft != lut_size) return error.EngramTableHeader;
        },
    }
}

pub const CodeWord = struct {
    code: u16 = 0,
    len: u8 = 0,
};

pub const LutEntry = packed struct(u16) {
    sym: u8,
    len: u8,
};

fn reverseBits12(msb_code: u32, len: u8) u16 {
    std.debug.assert(len >= 1 and len <= max_code_bits);
    const v: u12 = @intCast(msb_code);
    return @intCast(@bitReverse(v) >> @intCast(max_code_bits - len));
}

/// Builds canonical LSB-first encoder codewords from validated `.huff12` `code_lens`.
pub fn buildEncodeTable(code_lens: *const [256]u8) ![256]CodeWord {
    try validateStreamCode(.huff12, code_lens);
    var order: [256]u16 = undefined;
    var n: usize = 0;
    for (code_lens, 0..) |l, sym| {
        if (l > 0) {
            order[n] = (@as(u16, l) << 8) | @as(u16, @intCast(sym));
            n += 1;
        }
    }
    std.sort.insertion(u16, order[0..n], {}, std.sort.asc(u16));
    var out: [256]CodeWord = @splat(.{});
    var msb_cursor: u32 = 0;
    for (order[0..n]) |packed_key| {
        const len: u8 = @intCast(packed_key >> 8);
        const sym: u8 = @truncate(packed_key);
        const shift: u5 = @intCast(max_code_bits - len);
        const msb_code = msb_cursor >> shift;
        out[sym] = .{ .code = reverseBits12(msb_code, len), .len = len };
        msb_cursor += @as(u32, 1) << shift;
    }
    std.debug.assert(msb_cursor == lut_size);
    return out;
}

/// Builds a 4096-entry flat single-lookup decode LUT from validated `.huff12` `code_lens`.
pub fn buildDecodeLut(code_lens: *const [256]u8, lut: *[lut_size]LutEntry) !void {
    const words = try buildEncodeTable(code_lens);
    for (words, 0..) |w, sym| {
        if (w.len == 0) continue;
        const fill_count: usize = @as(usize, 1) << @intCast(max_code_bits - w.len);
        const entry: LutEntry = .{ .sym = @intCast(sym), .len = w.len };
        const step: usize = @as(usize, 1) << @intCast(w.len);
        var idx: usize = w.code;
        for (0..fill_count) |_| {
            lut[idx] = entry;
            idx += step;
        }
    }
}

/// Derives `(StreamMode, code_lens)` from global byte histogram `freq`.
/// Chooses `.const_byte` when only 1 byte value appears, `.raw` when 0 bytes appear or Huffman
/// offers < 0.5% bit savings over 8.0 bits/byte, and length-limited (`<= 12`-bit) `.huff12` otherwise.
pub fn trainStreamCode(freq: *const [256]u64) struct { mode: StreamMode, code_lens: [256]u8 } {
    var active: usize = 0;
    var single_sym: u8 = 0;
    var total: u64 = 0;
    const SymFreq = struct {
        sym: u8,
        freq: u64,
        fn less(_: void, a: @This(), b: @This()) bool {
            return if (a.freq != b.freq) a.freq < b.freq else a.sym < b.sym;
        }
    };
    var syms: [256]SymFreq = undefined;
    for (freq, 0..) |f, s| {
        if (f > 0) {
            single_sym = @intCast(s);
            syms[active] = .{ .sym = @intCast(s), .freq = f };
            active += 1;
            total +|= f;
        }
    }
    var lens: [256]u8 = @splat(0);
    if (active == 0 or total == 0) return .{ .mode = .raw, .code_lens = lens };
    if (active == 1) {
        lens[0] = single_sym;
        return .{ .mode = .const_byte, .code_lens = lens };
    }
    std.mem.sort(SymFreq, syms[0..active], {}, SymFreq.less);

    // Build standard binary Huffman tree over `active` leaves (`2 <= active <= 256`).
    const Node = struct { weight: u64, parent: u16 = 0 };
    var nodes: [512]Node = undefined;
    for (0..active) |i| nodes[i] = .{ .weight = syms[i].freq };
    var leaf_idx: usize = 0;
    var int_idx: usize = active;
    var int_end: usize = active;
    while ((active - leaf_idx) + (int_end - int_idx) > 1) {
        var pick: [2]usize = undefined;
        for (0..2) |k| {
            const take_leaf = leaf_idx < active and (int_idx >= int_end or nodes[leaf_idx].weight <= nodes[int_idx].weight);
            if (take_leaf) {
                pick[k] = leaf_idx;
                leaf_idx += 1;
            } else {
                pick[k] = int_idx;
                int_idx += 1;
            }
        }
        nodes[int_end] = .{ .weight = nodes[pick[0]].weight +| nodes[pick[1]].weight };
        nodes[pick[0]].parent = @intCast(int_end);
        nodes[pick[1]].parent = @intCast(int_end);
        int_end += 1;
    }

    var depths: [256]u8 = @splat(0);
    const root = int_end - 1;
    var kraft: i32 = 0;
    for (0..active) |i| {
        var d: u8 = 0;
        var cur = i;
        while (cur != root) : (cur = nodes[cur].parent) d += 1;
        if (d == 0) d = 1;
        if (d > max_code_bits) d = max_code_bits;
        depths[i] = d;
        kraft += @as(i32, 1) << @intCast(max_code_bits - d);
    }

    // Exact length-limited Kraft normalization to `lut_size` (`4096`).
    // `syms[0..active]` is sorted ascending by frequency (`0` = rarest, `active - 1` = most frequent).
    while (kraft > lut_size) {
        // Lengthen the rarest symbol with largest `d < max_code_bits` to shed excess Kraft weight cleanly.
        var best: ?usize = null;
        for (0..active) |i| {
            if (depths[i] < max_code_bits) {
                if (best == null or depths[i] > depths[best.?]) best = i;
            }
        }
        const idx = best.?;
        kraft -= @as(i32, 1) << @intCast(max_code_bits - 1 - depths[idx]);
        depths[idx] += 1;
    }
    while (kraft < lut_size) {
        const deficit = @as(i32, lut_size) - kraft;
        // Shorten the highest-frequency symbol whose weight increase `1 << (12 - d)` fits `deficit`.
        var chosen: ?usize = null;
        var i: usize = active;
        while (i > 0) {
            i -= 1;
            const d = depths[i];
            if (d >= 2) {
                const gain = @as(i32, 1) << @intCast(max_code_bits - d);
                if (gain <= deficit) {
                    chosen = i;
                    break;
                }
            }
        }
        const idx = chosen.?;
        kraft += @as(i32, 1) << @intCast(max_code_bits - depths[idx]);
        depths[idx] -= 1;
    }

    var coded_bits: u128 = 0;
    for (0..active) |i| {
        lens[syms[i].sym] = depths[i];
        coded_bits += @as(u128, syms[i].freq) * depths[i];
    }
    const raw_bits: u128 = @as(u128, total) * 8;
    // Skip Huffman when savings are under 0.5% (e.g. uniform mantissa bytes).
    if (coded_bits * 200 >= raw_bits * 199) {
        @memset(&lens, 0);
        return .{ .mode = .raw, .code_lens = lens };
    }
    return .{ .mode = .huff12, .code_lens = lens };
}

const BitWriter = struct {
    buf: []u8,
    byte_pos: usize = 0,
    bitbuf: u64 = 0,
    nbits: u6 = 0,
    overflow: bool = false,

    inline fn put(self: *BitWriter, code: u16, len: u8) void {
        self.bitbuf |= @as(u64, code) << self.nbits;
        const next_bits: u8 = @as(u8, self.nbits) + len;
        if (next_bits >= 32) {
            if (self.byte_pos + 4 <= self.buf.len) {
                std.mem.writeInt(u32, self.buf[self.byte_pos..][0..4], @truncate(self.bitbuf), .little);
                self.byte_pos += 4;
            } else {
                self.overflow = true;
            }
            self.bitbuf >>= 32;
            self.nbits = @intCast(next_bits - 32);
        } else {
            self.nbits = @intCast(next_bits);
        }
    }

    fn flushToBytes(self: *BitWriter) ?usize {
        if (self.overflow) return null;
        while (self.nbits > 0) {
            if (self.byte_pos >= self.buf.len) return null;
            self.buf[self.byte_pos] = @truncate(self.bitbuf);
            self.byte_pos += 1;
            self.bitbuf >>= 8;
            self.nbits -|= 8;
        }
        return self.byte_pos;
    }

    fn putBytesAligned(self: *BitWriter, src: []const u8) void {
        if (self.flushToBytes() == null) {
            self.overflow = true;
            return;
        }
        if (self.byte_pos + src.len > self.buf.len) {
            self.overflow = true;
            return;
        }
        @memcpy(self.buf[self.byte_pos..][0..src.len], src);
        self.byte_pos += src.len;
    }
};

const BitReader = struct {
    src: []const u8,
    byte_pos: usize = 0,
    bitbuf: u64 = 0,
    nbits: u8 = 0,

    inline fn refill(self: *BitReader) void {
        if (self.nbits > 56) return;
        if (self.byte_pos + 8 <= self.src.len) {
            const word = std.mem.readInt(u64, self.src[self.byte_pos..][0..8], .little);
            if (self.nbits == 0) {
                self.bitbuf = word;
                self.byte_pos += 8;
                self.nbits = 64;
            } else {
                const consume: usize = (64 - @as(usize, self.nbits)) >> 3;
                const take_bits: u6 = @intCast(consume << 3);
                const mask: u64 = (@as(u64, 1) << take_bits) - 1;
                self.bitbuf |= (word & mask) << @intCast(self.nbits);
                self.byte_pos += consume;
                self.nbits += take_bits;
            }
        } else {
            while (self.nbits <= 56 and self.byte_pos < self.src.len) {
                self.bitbuf |= @as(u64, self.src[self.byte_pos]) << @intCast(self.nbits);
                self.byte_pos += 1;
                self.nbits += 8;
            }
        }
    }

    inline fn decodeSym(self: *BitReader, lut: *const [lut_size]LutEntry) ?u8 {
        if (self.nbits < max_code_bits) self.refill();
        const e = lut[@as(usize, @truncate(self.bitbuf)) & lut_mask];
        if (self.nbits < e.len) return null;
        self.bitbuf >>= @intCast(e.len);
        self.nbits -= e.len;
        return e.sym;
    }

    inline fn getBit(self: *BitReader) ?u1 {
        if (self.nbits == 0) self.refill();
        if (self.nbits == 0) return null;
        const b: u1 = @truncate(self.bitbuf);
        self.bitbuf >>= 1;
        self.nbits -= 1;
        return b;
    }

    fn alignToByte(self: *BitReader) void {
        const drop: u8 = self.nbits & 7;
        if (drop > 0) {
            self.bitbuf >>= @intCast(drop);
            self.nbits -= drop;
        }
    }

    fn takeAlignedBytes(self: *BitReader, dst: []u8) bool {
        self.alignToByte();
        var i: usize = 0;
        while (self.nbits >= 8 and i < dst.len) : (i += 1) {
            dst[i] = @truncate(self.bitbuf);
            self.bitbuf >>= 8;
            self.nbits -= 8;
        }
        const rem = dst.len - i;
        if (self.byte_pos + rem > self.src.len) return false;
        if (rem > 0) {
            @memcpy(dst[i..], self.src[self.byte_pos..][0..rem]);
            self.byte_pos += rem;
        }
        return true;
    }
};

pub const RowEncoder = struct {
    meta: Meta,
    enc0: [256]CodeWord = @splat(.{}),
    enc1: [256]CodeWord = @splat(.{}),

    pub fn init(meta: Meta) !RowEncoder {
        try meta.validateGeometry();
        var self: RowEncoder = .{ .meta = meta };
        if (meta.mode0 == .huff12) self.enc0 = try buildEncodeTable(&meta.code_lens_0);
        if (meta.mode1 == .huff12) self.enc1 = try buildEncodeTable(&meta.code_lens_1);
        return self;
    }

    pub fn fromHistograms(
        freq0: *const [256]u64,
        freq1: *const [256]u64,
        rows: u64,
        head_dim: u32,
        sdim: u32,
        w_row: u32,
        uniform_scale_rows: u64,
    ) !RowEncoder {
        const raw_row = std.math.add(u32, w_row, sdim) catch return error.EngramTableGeometry;
        if (raw_row > std.math.maxInt(u16)) return error.EngramTableGeometry;
        // A group offset covers up to three groups of raw rows and their length bytes.
        if (@as(u64, block_rows - group_rows) * (@as(u64, raw_row) + 2) >= (1 << group_off_bits)) return error.EngramTableGeometry;
        const raw_bytes = std.math.mul(u64, rows, raw_row) catch return error.EngramTableSize;
        const tr0 = trainStreamCode(freq0);
        const tr1 = trainStreamCode(freq1);
        var use_uni = false;
        if (sdim > 1 and tr1.mode == .huff12 and uniform_scale_rows > 0) {
            var total1: u128 = 0;
            var bits1: u128 = 0;
            for (freq1, tr1.code_lens) |f, l| {
                total1 += f;
                bits1 += @as(u128, f) * l;
            }
            if (total1 > 0) {
                const gain = @as(u128, uniform_scale_rows) * @as(u128, sdim - 1) * bits1;
                const cost = @as(u128, rows) * total1;
                use_uni = gain > cost;
            }
        }
        return init(.{
            .rows = rows,
            .head_dim = head_dim,
            .sdim = sdim,
            .w_row = w_row,
            .min_row_bytes = 0,
            .len_elem_bytes = 1,
            .mode0 = tr0.mode,
            .mode1 = tr1.mode,
            .scale_uniform_flag = use_uni,
            .raw_bytes = raw_bytes,
            .payload_bytes = 0,
            .code_lens_0 = tr0.code_lens,
            .code_lens_1 = tr1.code_lens,
        });
    }

    fn putStream(bw: *BitWriter, mode: StreamMode, table: *const [256]CodeWord, bytes: []const u8) void {
        switch (mode) {
            .const_byte => {},
            .raw => bw.putBytesAligned(bytes),
            .huff12 => for (bytes) |b| {
                const cw = table[b];
                std.debug.assert(cw.len > 0);
                bw.put(cw.code, cw.len);
            },
        }
    }

    /// Encodes one row (`w` of length `w_row`, `s` of length `sdim`) into `out` (`out.len >= w_row + sdim`),
    /// returning the compressed slice (always `<= w_row + sdim` bytes; `== w_row + sdim` is the raw escape).
    pub fn encodeRow(self: *const RowEncoder, w: []const u8, s: []const u8, out: []u8) []const u8 {
        const wl: usize = self.meta.w_row;
        const sl: usize = self.meta.sdim;
        const raw_len: usize = wl + sl;
        std.debug.assert(w.len == wl and s.len == sl and out.len >= raw_len);
        if (self.meta.mode0 == .raw and self.meta.mode1 == .raw and !self.meta.scale_uniform_flag) {
            return emitRaw(w, s, out);
        }

        // Write candidate bitstream into `out[0 .. raw_len - 1]`; any overflow immediately triggers raw escape.
        var bw: BitWriter = .{ .buf = if (raw_len > 0) out[0 .. raw_len - 1] else out[0..0] };
        if (sl > 0) {
            // Scale stream precedes weights so resident-scale loading need not decode weight bytes.
            if (self.meta.scale_uniform_flag) {
                const s0 = s[0];
                const all_same = for (s[1..]) |v| {
                    if (v != s0) break false;
                } else true;
                if (all_same) {
                    bw.put(1, 1);
                    putStream(&bw, self.meta.mode1, &self.enc1, s[0..1]);
                } else {
                    bw.put(0, 1);
                    putStream(&bw, self.meta.mode1, &self.enc1, s);
                }
            } else {
                putStream(&bw, self.meta.mode1, &self.enc1, s);
            }
            putStream(&bw, self.meta.mode0, &self.enc0, w);
        } else {
            // BF16 (`sdim == 0`, `w_row = 2 * head_dim`): stream 0 = high bytes (sign+exp), stream 1 = low bytes.
            const hd: usize = self.meta.head_dim;
            switch (self.meta.mode0) {
                .const_byte => {},
                .raw => {
                    for (0..hd) |c| bw.put(w[2 * c + 1], 8);
                },
                .huff12 => for (0..hd) |c| {
                    const cw = self.enc0[w[2 * c + 1]];
                    bw.put(cw.code, cw.len);
                },
            }
            switch (self.meta.mode1) {
                .const_byte => {},
                .raw => {
                    if (bw.flushToBytes() == null) return emitRaw(w, s, out);
                    if (bw.byte_pos + hd > bw.buf.len) return emitRaw(w, s, out);
                    for (0..hd) |c| out[bw.byte_pos + c] = w[2 * c];
                    bw.byte_pos += hd;
                },
                .huff12 => for (0..hd) |c| {
                    const cw = self.enc1[w[2 * c]];
                    bw.put(cw.code, cw.len);
                },
            }
        }

        if (bw.flushToBytes()) |written| {
            std.debug.assert(written < raw_len);
            return out[0..written];
        }
        return emitRaw(w, s, out);
    }

    fn emitRaw(w: []const u8, s: []const u8, out: []u8) []const u8 {
        @memcpy(out[0..w.len], w);
        if (s.len > 0) @memcpy(out[w.len..][0..s.len], s);
        return out[0 .. w.len + s.len];
    }
};

pub const RowDecoder = struct {
    meta: Meta,
    lut0: [lut_size]LutEntry = undefined,
    lut1: [lut_size]LutEntry = undefined,

    pub fn init(meta: Meta) !RowDecoder {
        try meta.validateGeometry();
        var self: RowDecoder = .{ .meta = meta };
        if (meta.mode0 == .huff12) try buildDecodeLut(&meta.code_lens_0, &self.lut0);
        if (meta.mode1 == .huff12) try buildDecodeLut(&meta.code_lens_1, &self.lut1);
        return self;
    }

    fn decodeStream(br: *BitReader, mode: StreamMode, const_sym: u8, lut: *const [lut_size]LutEntry, dst: []u8) bool {
        switch (mode) {
            .const_byte => {
                @memset(dst, const_sym);
                return true;
            },
            .raw => return br.takeAlignedBytes(dst),
            .huff12 => {
                var i: usize = 0;
                while (i + 4 <= dst.len) : (i += 4) {
                    if (br.nbits < 4 * @as(u8, max_code_bits)) br.refill();
                    if (br.nbits >= 4 * @as(u8, max_code_bits)) {
                        inline for (0..4) |k| {
                            const e = lut[@as(usize, @truncate(br.bitbuf)) & lut_mask];
                            dst[i + k] = e.sym;
                            br.bitbuf >>= @intCast(e.len);
                            br.nbits -= e.len;
                        }
                    } else {
                        inline for (0..4) |k| {
                            dst[i + k] = br.decodeSym(lut) orelse return false;
                        }
                    }
                }
                while (i < dst.len) : (i += 1) {
                    dst[i] = br.decodeSym(lut) orelse return false;
                }
                return true;
            },
        }
    }

    /// Decodes only the MXFP8 `E8M0` scale stream (`sdim` bytes) from `comp` without decoding weight bytes.
    pub fn decodeScalesOnly(self: *const RowDecoder, comp: []const u8, s_out: []u8) bool {
        const wl: usize = self.meta.w_row;
        const sl: usize = self.meta.sdim;
        if (sl == 0 or s_out.len != sl) return false;
        const raw_len = wl + sl;
        if (comp.len > raw_len) return false;
        if (comp.len == raw_len) {
            @memcpy(s_out, comp[wl..raw_len]);
            return true;
        }
        var br: BitReader = .{ .src = comp };
        return self.decodeScalePrefix(&br, s_out);
    }

    fn decodeScalePrefix(self: *const RowDecoder, br: *BitReader, s_out: []u8) bool {
        if (self.meta.scale_uniform_flag) {
            const uniform = br.getBit() orelse return false;
            if (uniform == 1) {
                var one: [1]u8 = undefined;
                if (!decodeStream(br, self.meta.mode1, self.meta.code_lens_1[0], &self.lut1, &one)) return false;
                @memset(s_out, one[0]);
                return true;
            }
        }
        return decodeStream(br, self.meta.mode1, self.meta.code_lens_1[0], &self.lut1, s_out);
    }

    /// Decodes a compressed (or raw-escaped) row `comp` into `w_out` (`w_row` bytes) and optional `s_out`
    /// (`sdim` bytes; pass `null` when `sdim == 0` or when RAM-resident `ScaleBuf` supplies scales).
    pub fn decodeRow(self: *const RowDecoder, comp: []const u8, w_out: []u8, s_out: ?[]u8) bool {
        const wl: usize = self.meta.w_row;
        const sl: usize = self.meta.sdim;
        if (w_out.len != wl) return false;
        if (sl > 0) {
            if (s_out) |so| if (so.len != sl) return false;
        }
        const raw_len = wl + sl;
        if (comp.len > raw_len) return false;
        if (comp.len == raw_len) {
            @memcpy(w_out, comp[0..wl]);
            if (sl > 0) if (s_out) |so| @memcpy(so, comp[wl..raw_len]);
            return true;
        }

        var br: BitReader = .{ .src = comp };
        if (sl > 0) {
            if (s_out) |so| {
                if (!self.decodeScalePrefix(&br, so)) return false;
            } else {
                var sink: [64]u8 = undefined;
                var rem = sl;
                if (self.meta.scale_uniform_flag) {
                    const uniform = br.getBit() orelse return false;
                    if (uniform == 1) rem = 1;
                }
                while (rem > 0) {
                    const step = @min(rem, sink.len);
                    if (!decodeStream(&br, self.meta.mode1, self.meta.code_lens_1[0], &self.lut1, sink[0..step])) return false;
                    rem -= step;
                }
            }
            return decodeStream(&br, self.meta.mode0, self.meta.code_lens_0[0], &self.lut0, w_out);
        }

        // BF16 (`sdim == 0`): unpack high bytes (`2*c + 1`), then low bytes (`2*c`).
        const hd: usize = self.meta.head_dim;
        switch (self.meta.mode0) {
            .const_byte => {
                const c0 = self.meta.code_lens_0[0];
                for (0..hd) |c| w_out[2 * c + 1] = c0;
            },
            .raw => for (0..hd) |c| {
                if (br.nbits < 8) br.refill();
                if (br.nbits < 8) return false;
                w_out[2 * c + 1] = @truncate(br.bitbuf);
                br.bitbuf >>= 8;
                br.nbits -= 8;
            },
            .huff12 => for (0..hd) |c| {
                w_out[2 * c + 1] = br.decodeSym(&self.lut0) orelse return false;
            },
        }
        switch (self.meta.mode1) {
            .const_byte => {
                const c1 = self.meta.code_lens_1[0];
                for (0..hd) |c| w_out[2 * c] = c1;
            },
            .raw => {
                br.alignToByte();
                for (0..hd) |c| {
                    if (br.nbits >= 8) {
                        w_out[2 * c] = @truncate(br.bitbuf);
                        br.bitbuf >>= 8;
                        br.nbits -= 8;
                    } else {
                        if (br.byte_pos >= br.src.len) return false;
                        w_out[2 * c] = br.src[br.byte_pos];
                        br.byte_pos += 1;
                    }
                }
            },
            .huff12 => for (0..hd) |c| {
                w_out[2 * c] = br.decodeSym(&self.lut1) orelse return false;
            },
        }
        return true;
    }
};

/// One 16-row group of `<name>.data`: `n` length bytes (`len_elem_bytes` each, the row's length minus
/// `min_row_bytes`) then the group's `n` encoded rows; row `r` is the group's `k`-th.
pub const GroupSpan = struct {
    off: u64,
    len: u32,
    k: u32,
    n: u32,
};

pub fn readRecord(rec: *const [block_record_bytes]u8) struct { start: u64, offs: [3]u32 } {
    const start = std.mem.readInt(u64, rec[0..8], .little);
    const packed_offs = std.mem.readInt(u64, rec[8..16], .little);
    const m: u64 = (1 << group_off_bits) - 1;
    return .{ .start = start, .offs = .{
        @intCast(packed_offs & m),
        @intCast((packed_offs >> group_off_bits) & m),
        @intCast((packed_offs >> (2 * group_off_bits)) & m),
    } };
}

pub fn writeRecord(out: *[block_record_bytes]u8, start: u64, offs: [3]u32) void {
    std.mem.writeInt(u64, out[0..8], start, .little);
    const packed_offs: u64 = @as(u64, offs[0]) | (@as(u64, offs[1]) << group_off_bits) | (@as(u64, offs[2]) << (2 * group_off_bits));
    std.mem.writeInt(u64, out[8..16], packed_offs, .little);
}

/// Rows in the group holding row `r` of a `rows`-row table.
fn groupLen(rows: u64, r: u64) u32 {
    const g0 = r - (r % group_rows);
    return @intCast(@min(@as(u64, group_rows), rows - g0));
}

/// Resolves row `r`'s group inside `<name>.data` from `blocks_bytes` (`.blocks`: `[block_count + 1]`
/// 16-byte records, the last a sentinel whose start is `payload_bytes`).
pub fn locateGroup(meta: *const Meta, blocks_bytes: []const u8, r: u64) ?GroupSpan {
    if (r >= meta.rows) return null;
    const b: u64 = r / block_rows;
    const at = std.math.mul(u64, b, block_record_bytes) catch return null;
    if (at + 2 * block_record_bytes > blocks_bytes.len) return null;
    const i: usize = @intCast(at);
    return groupFromRecords(meta, blocks_bytes[i..][0 .. 2 * block_record_bytes], r);
}

/// `recs`: row `r`'s block record followed by the next one.
pub fn groupFromRecords(meta: *const Meta, recs: *const [2 * block_record_bytes]u8, r: u64) ?GroupSpan {
    if (r >= meta.rows) return null;
    const cur = readRecord(recs[0..block_record_bytes]);
    const next = readRecord(recs[block_record_bytes..]);
    if (next.start < cur.start or next.start > meta.payload_bytes) return null;
    const block_len = next.start - cur.start;
    const g: usize = @intCast((r % block_rows) / group_rows);
    const lo: u64 = if (g == 0) 0 else cur.offs[g - 1];
    const hi: u64 = if (g + 1 < groups_per_block) cur.offs[g] else block_len;
    if (lo > hi or hi > block_len) return null;
    const len = hi - lo;
    if (len > maxGroupBytes(meta)) return null;
    return .{ .off = cur.start + lo, .len = @intCast(len), .k = @intCast(r % group_rows), .n = groupLen(meta.rows, r) };
}

/// The most bytes one group takes: `group_rows` raw rows behind their length bytes.
pub fn maxGroupBytes(meta: *const Meta) usize {
    return group_rows * (@as(usize, meta.len_elem_bytes) + meta.rawRowBytes());
}

/// The most bytes one block takes.
pub fn maxBlockBytes(meta: *const Meta) usize {
    return groups_per_block * maxGroupBytes(meta);
}

fn lenDelta(meta: *const Meta, hdr: []const u8, j: usize) u32 {
    return if (meta.len_elem_bytes == 1) hdr[j] else std.mem.readInt(u16, hdr[j * 2 ..][0..2], .little);
}

/// Row `k` of a group's bytes (`n` rows), or null when the bytes do not hold it.
pub fn rowInGroup(meta: *const Meta, group: []const u8, k: u32, n: u32) ?[]const u8 {
    if (k >= n or n > group_rows) return null;
    const hdr_len = @as(usize, n) * meta.len_elem_bytes;
    if (group.len < hdr_len) return null;
    const hdr = group[0..hdr_len];
    var off: usize = hdr_len;
    for (0..k) |j| off += @as(usize, meta.min_row_bytes) + lenDelta(meta, hdr, j);
    const len: usize = @as(usize, meta.min_row_bytes) + lenDelta(meta, hdr, k);
    if (len > meta.rawRowBytes() or off + len > group.len) return null;
    return group[off..][0..len];
}

/// Lays one block's encoded rows (`rows.len <= block_rows`) out as groups in `out` (at least
/// `maxBlockBytes`) and returns its length and the record's group offsets. Every row is at least
/// `min_row_bytes` and at most `rawRowBytes`.
pub fn packBlock(meta: *const Meta, rows: []const []const u8, out: []u8) struct { len: usize, offs: [3]u32 } {
    std.debug.assert(rows.len > 0 and rows.len <= block_rows);
    const le: usize = meta.len_elem_bytes;
    var offs: [3]u32 = undefined;
    var at: usize = 0;
    var g: usize = 0;
    while (g < groups_per_block) : (g += 1) {
        if (g > 0) offs[g - 1] = @intCast(at);
        const lo = g * group_rows;
        if (lo >= rows.len) continue;
        const grp = rows[lo..@min(rows.len, lo + group_rows)];
        for (grp, 0..) |row, j| {
            const d: u16 = @intCast(row.len - meta.min_row_bytes);
            if (le == 1) out[at + j] = @intCast(d) else std.mem.writeInt(u16, out[at + j * 2 ..][0..2], d, .little);
        }
        at += grp.len * le;
        for (grp) |row| {
            @memcpy(out[at..][0..row.len], row);
            at += row.len;
        }
    }
    return .{ .len = at, .offs = offs };
}

/// Splits one block's bytes (as `packBlock` laid them out for `n_rows` rows) back into its rows,
/// accepting only an exact tiling of `block`.
pub fn unpackBlock(meta: *const Meta, block: []const u8, offs: [3]u32, n_rows: usize, out: [][]const u8) bool {
    if (n_rows == 0 or n_rows > block_rows or out.len < n_rows) return false;
    var at: usize = 0;
    var g: usize = 0;
    while (g < groups_per_block) : (g += 1) {
        if (g > 0 and offs[g - 1] != at) return false;
        const lo = g * group_rows;
        if (lo >= n_rows) continue;
        const n: u32 = @intCast(@min(n_rows - lo, group_rows));
        const hi: usize = if (g + 1 < groups_per_block and lo + group_rows < n_rows) offs[g] else block.len;
        if (hi < at or hi > block.len) return false;
        const grp = block[at..hi];
        var used: usize = @as(usize, n) * meta.len_elem_bytes;
        for (0..n) |j| {
            const row = rowInGroup(meta, grp, @intCast(j), n) orelse return false;
            out[lo + j] = row;
            used += row.len;
        }
        if (used != grp.len) return false;
        at = hi;
    }
    return at == block.len;
}

const testing = std.testing;

test "engram codec: skewed MXFP8 rows compress losslessly and round-trip bit-exactly including scales-only decode" {
    const rows: usize = 135;
    const head_dim: u32 = 256;
    const sdim: u32 = 8;
    var prng = std.Random.DefaultPrng.init(0xD541_E4F3);
    const rnd = prng.random();

    const raw_w = try testing.allocator.alloc(u8, rows * head_dim);
    defer testing.allocator.free(raw_w);
    const raw_s = try testing.allocator.alloc(u8, rows * sdim);
    defer testing.allocator.free(raw_s);

    var freq_w: [256]u64 = @splat(0);
    var freq_s: [256]u64 = @splat(0);
    for (0..rows) |r| {
        const uniform_row = (r % 3 != 0);
        const base_scale: u8 = if (rnd.uintLessThan(u8, 10) < 8) 120 else 119 + rnd.uintLessThan(u8, 3);
        for (0..sdim) |c| {
            const sc: u8 = if (uniform_row) base_scale else 118 + rnd.uintLessThan(u8, 5);
            raw_s[r * sdim + c] = sc;
            freq_s[sc] += 1;
        }
        for (0..head_dim) |c| {
            const sign: u8 = rnd.uintLessThan(u8, 2) << 7;
            const b6: u8 = if (rnd.uintLessThan(u16, 1000) < 988) (1 << 6) else 0;
            const b5: u8 = if (rnd.uintLessThan(u16, 1000) < 826) (1 << 5) else 0;
            const low: u8 = rnd.uintLessThan(u8, 32);
            const v: u8 = sign | b6 | b5 | low;
            raw_w[r * head_dim + c] = v;
            freq_w[v] += 1;
        }
    }

    const tr0 = trainStreamCode(&freq_w);
    const tr1 = trainStreamCode(&freq_s);
    try testing.expectEqual(StreamMode.huff12, tr0.mode);
    try testing.expectEqual(StreamMode.huff12, tr1.mode);

    var meta: Meta = .{
        .rows = rows,
        .head_dim = head_dim,
        .sdim = sdim,
        .w_row = head_dim,
        .min_row_bytes = 0,
        .len_elem_bytes = 1,
        .mode0 = tr0.mode,
        .mode1 = tr1.mode,
        .scale_uniform_flag = true,
        .raw_bytes = rows * (head_dim + sdim),
        .payload_bytes = 0,
        .code_lens_0 = tr0.code_lens,
        .code_lens_1 = tr1.code_lens,
    };

    const enc = try RowEncoder.init(meta);
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(testing.allocator);
    var row_lens = try testing.allocator.alloc(u16, rows);
    defer testing.allocator.free(row_lens);

    var min_len: u16 = std.math.maxInt(u16);
    var max_len: u16 = 0;
    var row_buf: [head_dim + sdim]u8 = undefined;
    for (0..rows) |r| {
        const comp = enc.encodeRow(
            raw_w[r * head_dim ..][0..head_dim],
            raw_s[r * sdim ..][0..sdim],
            &row_buf,
        );
        try testing.expect(comp.len <= head_dim + sdim);
        row_lens[r] = @intCast(comp.len);
        min_len = @min(min_len, @as(u16, @intCast(comp.len)));
        max_len = @max(max_len, @as(u16, @intCast(comp.len)));
        try payload.appendSlice(testing.allocator, comp);
    }
    try testing.expect(payload.items.len < rows * (head_dim + sdim) * 85 / 100);

    meta.min_row_bytes = min_len;
    meta.len_elem_bytes = if (max_len - min_len <= 255) 1 else 2;
    meta.payload_bytes = payload.items.len;

    var meta_raw: [meta_bytes]u8 = undefined;
    meta.encode(&meta_raw);
    const decoded_meta = try Meta.decode(&meta_raw);
    const dec = try RowDecoder.init(decoded_meta);

    const n_blocks: usize = @intCast(Meta.blockCount(rows));
    const blocks_bytes = try testing.allocator.alloc(u8, (n_blocks + 1) * block_record_bytes);
    defer testing.allocator.free(blocks_bytes);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(testing.allocator);
    const block_buf = try testing.allocator.alloc(u8, maxBlockBytes(&decoded_meta));
    defer testing.allocator.free(block_buf);
    var row_slices: [block_rows][]const u8 = undefined;
    var p_off: usize = 0;
    for (0..n_blocks) |bi| {
        const lo = bi * block_rows;
        const hi = @min(rows, lo + block_rows);
        for (lo..hi) |r| {
            row_slices[r - lo] = payload.items[p_off..][0..row_lens[r]];
            p_off += row_lens[r];
        }
        const pk = packBlock(&decoded_meta, row_slices[0 .. hi - lo], block_buf);
        writeRecord(blocks_bytes[bi * block_record_bytes ..][0..block_record_bytes], data.items.len, pk.offs);
        try data.appendSlice(testing.allocator, block_buf[0..pk.len]);

        var back: [block_rows][]const u8 = undefined;
        try testing.expect(unpackBlock(&decoded_meta, block_buf[0..pk.len], pk.offs, hi - lo, &back));
        for (lo..hi) |r| try testing.expectEqualSlices(u8, row_slices[r - lo], back[r - lo]);
        try testing.expect(!unpackBlock(&decoded_meta, block_buf[0 .. pk.len - 1], pk.offs, hi - lo, &back));
    }
    var dm = decoded_meta;
    dm.payload_bytes = data.items.len;
    writeRecord(blocks_bytes[n_blocks * block_record_bytes ..][0..block_record_bytes], data.items.len, .{ 0, 0, 0 });
    // One length byte per row is the whole index overhead the data carries.
    try testing.expectEqual(payload.items.len + rows * dm.len_elem_bytes, data.items.len);

    var got_w: [head_dim]u8 = undefined;
    var got_s: [sdim]u8 = undefined;
    var got_s_only: [sdim]u8 = undefined;
    for (0..rows) |r| {
        const gs = locateGroup(&dm, blocks_bytes, r).?;
        try testing.expect(gs.len <= maxGroupBytes(&dm));
        const slice = rowInGroup(&dm, data.items[@intCast(gs.off)..][0..gs.len], gs.k, gs.n).?;
        try testing.expect(dec.decodeRow(slice, &got_w, &got_s));
        try testing.expectEqualSlices(u8, raw_w[r * head_dim ..][0..head_dim], &got_w);
        try testing.expectEqualSlices(u8, raw_s[r * sdim ..][0..sdim], &got_s);

        // Scales-only and null-scales (`ScaleBuf` resident arm) paths must also match bit-for-bit.
        try testing.expect(dec.decodeScalesOnly(slice, &got_s_only));
        try testing.expectEqualSlices(u8, raw_s[r * sdim ..][0..sdim], &got_s_only);
        @memset(&got_w, 0);
        try testing.expect(dec.decodeRow(slice, &got_w, null));
        try testing.expectEqualSlices(u8, raw_w[r * head_dim ..][0..head_dim], &got_w);
    }
    try testing.expect(locateGroup(&dm, blocks_bytes, rows) == null);
    // A sentinel past the payload is refused.
    writeRecord(blocks_bytes[n_blocks * block_record_bytes ..][0..block_record_bytes], data.items.len + 1, .{ 0, 0, 0 });
    try testing.expect(locateGroup(&dm, blocks_bytes, rows - 1) == null);
}

test "engram codec: BF16 plane-split and adversarial uniform noise round-trip bit-exactly with raw escape" {
    const rows: usize = 70;
    const head_dim: u32 = 96;
    const w_row: u32 = 2 * head_dim;
    var prng = std.Random.DefaultPrng.init(0xBEEF_1696);
    const rnd = prng.random();

    const raw_bf16 = try testing.allocator.alloc(u8, rows * w_row);
    defer testing.allocator.free(raw_bf16);
    var f_hi: [256]u64 = @splat(0);
    var f_lo: [256]u64 = @splat(0);
    for (0..rows) |r| {
        for (0..head_dim) |c| {
            // Rows 0..60: typical BF16 embedding weights (concentrated exponent); rows 60..70: uniform random noise (forces raw escape).
            const lo: u8 = rnd.int(u8);
            const hi: u8 = if (r < 60) ((rnd.uintLessThan(u8, 2) << 7) | (0x3B + rnd.uintLessThan(u8, 4))) else rnd.int(u8);
            raw_bf16[r * w_row + 2 * c] = lo;
            raw_bf16[r * w_row + 2 * c + 1] = hi;
            f_hi[hi] += 1;
            f_lo[lo] += 1;
        }
    }

    const tr0 = trainStreamCode(&f_hi);
    const tr1 = trainStreamCode(&f_lo);
    try testing.expectEqual(StreamMode.huff12, tr0.mode);
    try testing.expectEqual(StreamMode.raw, tr1.mode);

    const meta: Meta = .{
        .rows = rows,
        .head_dim = head_dim,
        .sdim = 0,
        .w_row = w_row,
        .min_row_bytes = 0,
        .len_elem_bytes = 1,
        .mode0 = tr0.mode,
        .mode1 = tr1.mode,
        .scale_uniform_flag = false,
        .raw_bytes = rows * w_row,
        .payload_bytes = 0,
        .code_lens_0 = tr0.code_lens,
        .code_lens_1 = tr1.code_lens,
    };
    const enc = try RowEncoder.init(meta);
    const dec = try RowDecoder.init(meta);

    var buf: [w_row]u8 = undefined;
    var got: [w_row]u8 = undefined;
    var escaped: usize = 0;
    var compressed: usize = 0;
    for (0..rows) |r| {
        const src = raw_bf16[r * w_row ..][0..w_row];
        const comp = enc.encodeRow(src, &.{}, &buf);
        try testing.expect(comp.len <= w_row);
        if (comp.len == w_row) escaped += 1 else compressed += 1;
        try testing.expect(dec.decodeRow(comp, &got, null));
        try testing.expectEqualSlices(u8, src, &got);
    }
    try testing.expect(compressed >= 55);
    try testing.expect(escaped >= 5);
}

test "engram codec: constant 1-symbol stream uses 0-bit const_byte mode and Kraft validator rejects malformed lengths" {
    var freq: [256]u64 = @splat(0);
    freq[0x38] = 1024;
    const tr = trainStreamCode(&freq);
    try testing.expectEqual(StreamMode.const_byte, tr.mode);
    try testing.expectEqual(@as(u8, 0x38), tr.code_lens[0]);

    var bad_lens: [256]u8 = @splat(0);
    bad_lens[0] = 1;
    bad_lens[1] = 2; // Kraft sum = 2048 + 1024 = 3072 != 4096
    try testing.expectError(error.EngramTableHeader, validateStreamCode(.huff12, &bad_lens));
}
