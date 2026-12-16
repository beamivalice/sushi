//! Pure header parser and file validator for merged `ngram_table.bin` files
//! (safetensors container: either raw BF16 `bits=16` or affine 2/3/4/5/6/8-bit
//! `weight`/`scales`/`biases`). Links no MLX.
const std = @import("std");

pub const MAX_HEADER_BYTES: u64 = 64 << 20;

pub const Parsed = struct {
    rows: u64,
    dim: u32,
    bits: u32,
    group_size: u32,
    w_off: u64,
    s_off: u64,
    b_off: u64,
    wcols: u32,
    scols: u32,
    has_format_stamp: bool,
};

/// Quantized widths packed by the converter and unpacked by `NgramTable`.
pub fn bitsSupported(bits: u32) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8 => true,
        else => false,
    };
}

const HeaderRegion = struct {
    rows: u64,
    cols: u64,
    start: u64, // relative to the data section, as the header spells it
    end: u64,

    fn overlaps(a: HeaderRegion, b: HeaderRegion) bool {
        return a.start < b.end and b.start < a.end;
    }
};

/// One header entry, every access checked and the region proven to hold exactly
/// `rows x cols x elem` bytes inside the file.
fn headerRegion(
    obj: std.json.ObjectMap,
    key: []const u8,
    dtype: []const u8,
    elem: u64,
    file_size: u64,
    data_off: u64,
) !HeaderRegion {
    const v = obj.get(key) orelse return error.NgramTableHeader;
    if (v != .object) return error.NgramTableHeader;
    const o = v.object;
    const dt = o.get("dtype") orelse return error.NgramTableHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.NgramTableHeader;
    const shape = o.get("shape") orelse return error.NgramTableHeader;
    if (shape != .array or shape.array.items.len != 2) return error.NgramTableHeader;
    if (shape.array.items[0] != .integer or shape.array.items[1] != .integer) return error.NgramTableHeader;
    const dofs = o.get("data_offsets") orelse return error.NgramTableHeader;
    if (dofs != .array or dofs.array.items.len != 2) return error.NgramTableHeader;
    if (dofs.array.items[0] != .integer or dofs.array.items[1] != .integer) return error.NgramTableHeader;

    const rows_i = shape.array.items[0].integer;
    const cols_i = shape.array.items[1].integer;
    const start_i = dofs.array.items[0].integer;
    const end_i = dofs.array.items[1].integer;
    if (rows_i <= 0 or cols_i <= 0 or start_i < 0 or end_i < start_i) return error.NgramTableRegion;
    const r: HeaderRegion = .{
        .rows = @intCast(rows_i),
        .cols = @intCast(cols_i),
        .start = @intCast(start_i),
        .end = @intCast(end_i),
    };
    if (r.cols > std.math.maxInt(u32) or r.rows > std.math.maxInt(u32)) return error.NgramTableRegion;
    const need = std.math.mul(u64, r.rows, r.cols * elem) catch return error.NgramTableRegion;
    if (r.end - r.start != need) return error.NgramTableRegion;
    const abs_end = std.math.add(u64, data_off, r.end) catch return error.NgramTableTruncated;
    if (abs_end > file_size) return error.NgramTableTruncated;
    return r;
}

/// Parses and validates a merged `ngram_table.bin` JSON header against `file_size`.
pub fn parse(allocator: std.mem.Allocator, file_size: u64, header: []const u8, data_off: u64) !Parsed {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.NgramTableHeader;
    if (parsed != .object) return error.NgramTableHeader;
    const obj = parsed.object;
    const meta_v = obj.get("__metadata__") orelse return error.NgramTableHeader;
    if (meta_v != .object) return error.NgramTableHeader;
    const meta = meta_v.object;
    const has_format_stamp = if (meta.get("format")) |f| blk: {
        if (f != .string or !std.mem.eql(u8, f.string, "mlx-serve-ngram")) return error.NgramTableHeader;
        break :blk true;
    } else false;
    const bits_v = meta.get("bits") orelse return error.NgramTableHeader;
    const gs_v = meta.get("group_size") orelse return error.NgramTableHeader;
    if (bits_v != .string or gs_v != .string) return error.NgramTableHeader;
    const bits: u32 = std.fmt.parseInt(u32, bits_v.string, 10) catch return error.NgramTableHeader;
    const gs: u32 = std.fmt.parseInt(u32, gs_v.string, 10) catch return error.NgramTableHeader;
    if (bits == 16) {
        // A bf16 table is one raw region: the row IS the embedding, no groups.
        const raw = try headerRegion(obj, "weight", "BF16", 2, file_size, data_off);
        return .{
            .rows = raw.rows,
            .dim = @intCast(raw.cols),
            .bits = 16,
            .group_size = 0,
            .w_off = data_off + raw.start,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
            .has_format_stamp = has_format_stamp,
        };
    }
    if (!bitsSupported(bits)) return error.NgramTableBits;
    if (gs == 0 or gs > 1024) return error.NgramTableBits;

    const w = try headerRegion(obj, "weight", "U32", 4, file_size, data_off);
    const sc = try headerRegion(obj, "scales", "BF16", 2, file_size, data_off);
    const bi = try headerRegion(obj, "biases", "BF16", 2, file_size, data_off);
    // The three regions describe the same rows and may not overlap.
    if (sc.rows != w.rows or bi.rows != w.rows or sc.cols != bi.cols) return error.NgramTableRegion;
    if (w.overlaps(sc) or w.overlaps(bi) or sc.overlaps(bi)) return error.NgramTableRegion;

    const dim: u64 = sc.cols * gs;
    if (dim > std.math.maxInt(u32)) return error.NgramTableRegion;
    if (dim * bits != w.cols * 32) return error.NgramTableHeader;

    return .{
        .rows = w.rows,
        .dim = @intCast(dim),
        .bits = bits,
        .group_size = gs,
        .w_off = data_off + w.start,
        .s_off = data_off + sc.start,
        .b_off = data_off + bi.start,
        .wcols = @intCast(w.cols),
        .scols = @intCast(sc.cols),
        .has_format_stamp = has_format_stamp,
    };
}

/// Validates a `ngram_table.bin` file (following symlinks) by reading only its safetensors header
/// and verifying every declared tensor region lies within the file's size.
pub fn validateFile(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, sub_path: []const u8) !Parsed {
    const file = try dir.openFile(io, sub_path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file or st.size < 8) return error.NgramTableTruncated;
    const size: u64 = st.size;
    var hlen_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &hlen_buf, 0) != hlen_buf.len) return error.NgramTableTruncated;
    const hlen_u64 = std.mem.readInt(u64, &hlen_buf, .little);
    if (hlen_u64 == 0 or hlen_u64 > size - 8 or hlen_u64 > MAX_HEADER_BYTES) return error.NgramTableTruncated;
    const hlen: usize = @intCast(hlen_u64);
    const header = try allocator.alloc(u8, hlen);
    defer allocator.free(header);
    if (try file.readPositionalAll(io, header, 8) != hlen) return error.NgramTableTruncated;
    return parse(allocator, size, header, 8 + hlen_u64);
}
