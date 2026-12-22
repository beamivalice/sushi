//! Pure MLX-backed QSA head-mark types shared across `trunk.zig`, `arch/prefix.zig`,
//! `arch/sched_types.zig`, and `qwen4_qsa_state.zig` without importing any `src/<arch>/`.
const std = @import("std");
const mlx = @import("../tensor.zig");
const disk_format = @import("../disk_format.zig");
const prefix_policy = @import("../prefix_policy.zig");
const round_cost_mod = @import("../round_cost.zig");

/// Raw indexer ring width retained per QSA layer for partial-accept speculative rollbacks.
pub const QSA_RING_ROWS: c_int = 32;

/// Widest `indexer_compress_ratio` the ring serves; past it a checkpoint is refused at load.
pub const QSA_MAX_COMPRESS_RATIO: c_int = 8;

comptime {
    std.debug.assert(QSA_RING_ROWS >= @as(c_int, @intCast(round_cost_mod.MAX_WIDTH)) + QSA_MAX_COMPRESS_RATIO + 1);
}

/// The `pos % ratio` raw indexer rows ending at MTP-head row `pos`, copied while the ring
/// still held them.
pub const QsaHeadMark = struct {
    pos: c_int = 0,
    rows: mlx.mlx_array = .{ .ctx = null },
};

/// Marks a head keeps.
pub const QSA_HEAD_MARKS_MAX: usize = disk_format.HEAD_MARKS_MAX;

/// One owner of a head's marks: the live head holds one, its committed snapshot a
/// refcount-sharing copy. Positions ascend.
pub const QsaHeadMarkSet = struct {
    items: [QSA_HEAD_MARKS_MAX]QsaHeadMark = @splat(.{}),
    len: usize = 0,

    pub fn slice(self: *const QsaHeadMarkSet) []const QsaHeadMark {
        return self.items[0..self.len];
    }

    /// A second owner for every mark; both sets then free independently.
    pub fn share(src: []const QsaHeadMark) QsaHeadMarkSet {
        var out: QsaHeadMarkSet = .{};
        for (src) |m| {
            if (m.rows.ctx == null or out.len == QSA_HEAD_MARKS_MAX) continue;
            var arr = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&arr, m.rows);
            out.items[out.len] = .{ .pos = m.pos, .rows = arr };
            out.len += 1;
        }
        return out;
    }

    pub fn deinit(self: *QsaHeadMarkSet) void {
        for (self.items[0..self.len]) |*m| {
            if (m.rows.ctx != null) _ = mlx.mlx_array_free(m.rows);
            m.* = .{};
        }
        self.len = 0;
    }

    pub fn bytes(self: *const QsaHeadMarkSet) u64 {
        var total: u64 = 0;
        for (self.items[0..self.len]) |m| {
            if (m.rows.ctx == null) continue;
            total += @as(u64, mlx.mlx_array_size(m.rows)) * @as(u64, mlx.mlx_array_itemsize(m.rows));
        }
        return total;
    }

    pub fn find(self: *const QsaHeadMarkSet, pos: c_int) ?mlx.mlx_array {
        for (self.items[0..self.len]) |m| {
            if (m.pos == pos and m.rows.ctx != null) return m.rows;
        }
        return null;
    }

    pub fn dropAbove(self: *QsaHeadMarkSet, pos: c_int) void {
        var i = self.len;
        while (i > 0 and self.items[i - 1].pos > pos) : (i -= 1) {
            if (self.items[i - 1].rows.ctx != null) _ = mlx.mlx_array_free(self.items[i - 1].rows);
            self.items[i - 1] = .{};
        }
        self.len = i;
    }

    pub fn dropAt(self: *QsaHeadMarkSet, idx: usize) void {
        if (self.items[idx].rows.ctx != null) _ = mlx.mlx_array_free(self.items[idx].rows);
        var i = idx;
        while (i + 1 < self.len) : (i += 1) self.items[i] = self.items[i + 1];
        self.items[self.len - 1] = .{};
        self.len -= 1;
    }

    pub fn put(self: *QsaHeadMarkSet, pos: c_int, rows: mlx.mlx_array) void {
        self.dropAbove(pos);
        if (self.len > 0 and self.items[self.len - 1].pos == pos) self.dropAt(self.len - 1);
        if (self.len == QSA_HEAD_MARKS_MAX) {
            self.dropAt(prefix_policy.spanPreservingDropIndex(QsaHeadMark, self.slice(), markPosOf, .min_span_recency, null));
        }
        self.items[self.len] = .{ .pos = pos, .rows = rows };
        self.len += 1;
    }
};

pub fn markPosOf(m: *const QsaHeadMark) usize {
    return @intCast(@max(m.pos, 0));
}
