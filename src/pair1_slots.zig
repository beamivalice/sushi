//! Two-projection PAIR1 cache geometry shared by catalog planning and Cooler views.
const std = @import("std");

pub const columns = [_][]const u8{ "w1.trellis_pm", "w1.suh", "w1.svh", "w2.trellis_pm", "w2.suh", "w2.svh" };
const page = 16384;

pub fn allocation(payload: u64, slots: u64, experts: u64) u64 {
    return std.mem.alignForward(u64, payload + metaBytes(slots) + (experts + 1) * 4, page);
}

pub const Layer = struct {
    strides: [6]usize = @splat(0),

    pub fn include(self: *Layer, col: usize, bytes: usize) void {
        self.strides[col] = @max(self.strides[col], bytes);
    }

    pub fn offset(self: Layer, slots: usize, col: usize) usize {
        var n: usize = 0;
        for (self.strides[0..col]) |size| n += size;
        return n * slots;
    }

    pub fn specOffset(self: Layer, slots: usize) usize {
        return self.offset(slots, 6) + metaBytes(slots);
    }

    pub fn slabBytes(self: Layer, slots: usize, experts: usize) usize {
        return allocation(self.offset(slots, 6), slots, experts);
    }
};

fn metaBytes(slots: usize) usize {
    return std.mem.alignForward(usize, slots * 3 * 4, 256);
}

// Trellises and paired sign vectors sum to multiples of 256 bytes. Only the
// residue of each stride affects page padding, even for mixed-rate layers.
pub const Slabs = struct {
    pages: u32 = 0,
    counts: [page / 256]u8 = @splat(0),

    pub fn add(self: *Slabs, layer: Layer) !void {
        const bytes = layer.offset(1, 6);
        if (bytes % 256 != 0) return error.InvalidExpertGeometry;
        const bin = bytes % page / 256;
        self.counts[bin] = try std.math.add(u8, self.counts[bin], 1);
        self.pages += @intCast(bytes / page);
    }

    pub fn bytesFor(self: Slabs, slots: u64, experts: u16) u64 {
        var total = self.pages * slots * page;
        for (self.counts, 0..) |n, i| {
            total += n * allocation(i * 256 * slots, slots, experts);
        }
        return total;
    }
};
