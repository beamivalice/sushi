//! Page-aligned positioned reads for `F_NOCACHE` descriptors, with bounded scratch space.
//!
//! macOS only takes the `F_NOCACHE` fast path (no UBC page-cache population) when
//! the file offset AND the user buffer address are page-aligned; length alignment
//! is not required (verified with `mincore` on Apple Silicon, 16 KiB pages: a
//! 24 MiB unaligned pread leaves ~23 MiB resident, an offset+buffer-aligned one
//! leaves 0). Each read window starts at a page-floored file offset with a
//! page-aligned buffer. `scratch` must be at
//! least one page, page-multiple-sized, and page-aligned; it is reused per
//! window and never retained. A short read ending in the skipped prefix
//! requires a continuation at the exact next byte to distinguish EOF.
//! At EOF a short read may truncate the trailing alignment padding but
//! never the requested payload (`error.FillShortRead`).
const std = @import("std");
const io_util = @import("io_util.zig");

pub const scratch_bytes: usize = 2 << 20;
/// Cap single `pread(2)` calls well below macOS `INT_MAX` (2 GiB - 1), where `pread` returns `EINVAL`.
pub const max_pread_bytes: usize = 1 << 30;

const FileReader = struct {
    fd: std.c.fd_t,
    fn pread(self: FileReader, dst: []u8, offset: u64) !usize {
        const req_len = @min(dst.len, max_pread_bytes);
        _ = io_util.checkedOffT(offset, req_len) orelse return error.FillReadFailed;
        const off = io_util.checkedOffT(offset, 0) orelse return error.FillReadFailed;
        while (true) {
            const n = std.c.pread(self.fd, dst.ptr, req_len, off);
            if (n >= 0) return @intCast(n);
            if (std.c._errno().* != @backingInt(std.c.E.INTR)) return error.FillReadFailed;
        }
    }
};

pub fn read(fd: std.c.fd_t, dst: []u8, offset: u64, scratch: []u8) !void {
    var done: usize = 0;
    try readWithPartial(FileReader{ .fd = fd }, dst, offset, scratch, &done);
}

/// Like `read`, but records the exact number of payload bytes copied into `dst` in `out_done`
/// even when returning `error.FillShortRead` or `error.FillReadFailed`.
pub fn readPartial(fd: std.c.fd_t, dst: []u8, offset: u64, scratch: []u8, out_done: *usize) !void {
    try readWithPartial(FileReader{ .fd = fd }, dst, offset, scratch, out_done);
}

fn readWith(reader: anytype, dst: []u8, offset: u64, scratch: []u8) !void {
    var done: usize = 0;
    try readWithPartial(reader, dst, offset, scratch, &done);
}

fn readWithPartial(reader: anytype, dst: []u8, offset: u64, scratch: []u8, out_done: *usize) !void {
    out_done.* = 0;
    if (dst.len == 0) return;
    _ = io_util.checkedOffT(offset, dst.len) orelse return error.FillReadFailed;
    const page = std.heap.pageSize();
    if (scratch.len < page or scratch.len % page != 0 or @intFromPtr(scratch.ptr) % page != 0) return error.FillReadFailed;
    var done: usize = 0;
    errdefer out_done.* = done;
    while (done < dst.len) {
        const at = offset + done;
        const rest = dst[done..];
        if (at % page == 0 and @intFromPtr(rest.ptr) % page == 0 and rest.len >= page) {
            const capped = @min(rest.len, max_pread_bytes);
            const len = capped - capped % page;
            const n = try reader.pread(rest[0..len], at);
            if (n == 0) return error.FillShortRead;
            done += n;
            continue;
        }
        const head: usize = @intCast(at % page);
        // scratch.len is a page multiple, so head+take <= scratch.len keeps the
        // page-rounded span inside scratch: alignForward(x) <= scratch.len
        // whenever x <= scratch.len.
        const take = @min(rest.len, scratch.len - head);
        const span = std.mem.alignForward(usize, head + take, page);
        const base_off = at - head;
        // Loop if a non-EOF short read returns <= head bytes so we distinguish
        // true EOF (n == 0) from short partial reads on FUSE/network filesystems.
        var filled: usize = 0;
        while (filled <= head) {
            const n = try reader.pread(scratch[filled..span], base_off + filled);
            if (n == 0) return error.FillShortRead;
            filled += n;
        }
        const copied = @min(take, filled - head);
        @memcpy(rest[0..copied], scratch[head..][0..copied]);
        done += copied;
    }
    out_done.* = done;
}

const CheckedReader = struct {
    bytes: []const u8,
    calls: usize = 0,
    direct_calls: usize = 0,
    destination: usize = 0,
    short_once: bool = false,
    remainder: []u8 = &.{},
    next_offset: u64 = 0,

    fn pread(self: *CheckedReader, dst: []u8, offset: u64) !usize {
        const page = std.heap.pageSize();
        if (@intFromPtr(dst.ptr) % page != 0 or offset % page != 0 or dst.len % page != 0) {
            // Only the exact suffix of a short read can continue unaligned.
            try std.testing.expect(self.remainder.len != 0);
            try std.testing.expectEqual(self.next_offset, offset);
            try std.testing.expectEqual(self.remainder.ptr, dst.ptr);
            try std.testing.expectEqual(self.remainder.len, dst.len);
        }
        self.remainder = &.{};
        try std.testing.expect(dst.len <= max_pread_bytes);
        self.calls += 1;
        if (@intFromPtr(dst.ptr) == self.destination) self.direct_calls += 1;
        if (offset >= self.bytes.len) return 0;
        var n = @min(dst.len, self.bytes.len - @as(usize, @intCast(offset)));
        if (self.short_once) {
            self.short_once = false;
            n = @min(n, 37);
        }
        self.remainder = dst[n..];
        self.next_offset = offset + n;
        @memcpy(dst[0..n], self.bytes[@intCast(offset)..][0..n]);
        return n;
    }
};

test "uncached reads align every syscall and preserve unaligned payloads and EOF" {
    const a = std.testing.allocator;
    const page = std.heap.pageSize();
    const source = try a.alloc(u8, page * 5 + 31);
    defer a.free(source);
    var rng = std.Random.DefaultPrng.init(0x91ac_ed53);
    rng.random().bytes(source);
    const backing = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_max), source.len + page);
    defer a.free(backing);
    const scratch = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_max), page * 2);
    defer a.free(scratch);

    for ([_]usize{ 0, 1, 8, page - 1, page, page + 13 }) |offset| {
        for ([_]usize{ 0, 3, 256 }) |misalignment| {
            for ([_]usize{ 1, page - 1, page, page * 2 + 17, source.len - offset }) |len| {
                if (len > source.len - offset) continue;
                @memset(backing, 0xA5);
                const dst = backing[misalignment..][0..len];
                var reader = CheckedReader{ .bytes = source, .destination = @intFromPtr(dst.ptr) };
                try readWith(&reader, dst, offset, scratch);
                try std.testing.expectEqualSlices(u8, source[offset..][0..len], dst);
                for (backing[0..misalignment]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
                for (backing[misalignment + len ..]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
            }
        }
    }
    var empty = CheckedReader{ .bytes = source };
    try readWith(&empty, backing[0..0], std.math.maxInt(u64), &.{});
    try std.testing.expectEqual(@as(usize, 0), empty.calls);
    // A non-empty read with unusable scratch fails cleanly (never a raw pread,
    // never a panic from slicing past the window).
    try std.testing.expectError(error.FillReadFailed, readWith(&empty, backing[0..8], 0, &.{}));
    try std.testing.expectError(error.FillReadFailed, readWith(&empty, backing[0..8], 0, backing[1..][0..page]));

    var aligned = CheckedReader{ .bytes = source, .destination = @intFromPtr(backing.ptr) };
    try readWith(&aligned, backing[0 .. page * 2], 0, scratch);
    try std.testing.expectEqual(@as(usize, 1), aligned.direct_calls);

    // One-page scratch with a head that leaves no room for a rounded-up span:
    // take must shrink to fit instead of overrunning scratch.
    const tiny = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_max), page);
    defer a.free(tiny);
    {
        var r = CheckedReader{ .bytes = source };
        const dst = backing[5..][0 .. page * 2 + 3];
        try readWith(&r, dst, page - 3, tiny);
        try std.testing.expectEqualSlices(u8, source[page - 3 ..][0 .. page * 2 + 3], dst);
    }
    var short = CheckedReader{ .bytes = source, .short_once = true };
    try readWith(&short, backing[3..][0 .. page * 3], 13, scratch);
    try std.testing.expectEqualSlices(u8, source[13..][0 .. page * 3], backing[3..][0 .. page * 3]);

    // Non-EOF short read returning fewer bytes than `head` (37 <= 50) must continue
    // filling rather than falsely failing with FillShortRead.
    var sub_head = CheckedReader{ .bytes = source, .short_once = true };
    try readWith(&sub_head, backing[3..][0..100], 50, scratch);
    try std.testing.expectEqualSlices(u8, source[50..][0..100], backing[3..][0..100]);

    // Partial read before EOF reports exact payload bytes delivered in out_done.
    var partial_done: usize = 0;
    try std.testing.expectError(error.FillShortRead, readWithPartial(&short, backing[3..][0..64], source.len - 25, scratch, &partial_done));
    try std.testing.expectEqual(@as(usize, 25), partial_done);
    try std.testing.expectEqualSlices(u8, source[source.len - 25 ..], backing[3..][0..25]);

    try std.testing.expectError(error.FillShortRead, readWith(&short, backing[0..32], source.len - 31, scratch));
    try std.testing.expectError(error.FillReadFailed, readWith(&short, backing[0..32], std.math.maxInt(u64) - 4, scratch));
}

test "uncached file reads preserve offsets across scratch windows and a partial EOF page" {
    const t = std.testing;
    const a = t.allocator;
    const page = std.heap.pageSize();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const source = try a.alloc(u8, scratch_bytes + page + 37);
    defer a.free(source);
    var rng = std.Random.DefaultPrng.init(0x1fea_53d7);
    rng.random().bytes(source);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "weights.bin", .data = source });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &dir_buf);
    const path = try std.fmt.allocPrintSentinel(a, "{s}/weights.bin", .{dir_buf[0..n]}, 0);
    defer a.free(path);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);
    if (@import("builtin").os.tag == .macos) {
        try t.expectEqual(@as(c_int, 0), std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1)));
    }
    const scratch = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_max), scratch_bytes);
    defer a.free(scratch);
    const backing = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_max), source.len + page);
    defer a.free(backing);
    @memset(backing, 0xA5);
    const offset = page + 13;
    const len = source.len - offset;
    try read(fd, backing[3..][0..len], offset, scratch);
    try t.expectEqualSlices(u8, source[offset..], backing[3..][0..len]);
    for (backing[0..3]) |b| try t.expectEqual(@as(u8, 0xA5), b);
    for (backing[3 + len ..]) |b| try t.expectEqual(@as(u8, 0xA5), b);
    try read(fd, backing[0..page], page, scratch);
    try t.expectEqualSlices(u8, source[page..][0..page], backing[0..page]);
    var partial: usize = 0;
    try t.expectError(error.FillShortRead, readPartial(fd, backing[0..38], source.len - 37, scratch, &partial));
    try t.expectEqual(@as(usize, 37), partial);
    try t.expectError(error.FillReadFailed, read(-1, backing[0..page], 0, scratch));
}
