const std = @import("std");
const storage = @import("storage.zig");
const Tensor = storage.Tensor;

fn aligned(t: *const Tensor) bool {
    return (t.store.at + t.offset) % 8 == 0;
}

// One index must cover the full word. Table strides are in elements,
// while the independent index tensor keeps its own units.
pub fn takeLanes(t: *const Tensor, out: *const Tensor, axis: usize) usize {
    const bytes = storage.itemSize(t.dtype);
    if ((bytes != 2 and bytes != 4) or axis + 1 >= t.ndim or !aligned(t) or !aligned(out)) return 1;
    const lanes = 8 / bytes;
    const last = t.ndim - 1;
    if (t.strides[last] != 1 or @as(usize, @intCast(t.shape[last])) % lanes != 0) return 1;
    for (t.strides[0..last]) |stride| if (stride % lanes != 0) return 1;
    return lanes;
}

// The caller has checked row contiguity and a nonzero u32 output size,
// so every part's axis span also fits u32.
pub fn concatWide(parts: []const *Tensor, out: *const Tensor, axis: usize, inner: u32) bool {
    if (storage.itemSize(out.dtype) != 2 or !aligned(out)) return false;
    for (parts) |part| {
        if (!aligned(part) or @as(u32, @intCast(part.shape[axis])) * inner % 4 != 0) return false;
    }
    return true;
}

test "stock packed take requires aligned source, result and strides, including broadcast views" {
    const expect = std.testing.expectEqual;
    var slab: storage.Store = undefined;
    slab.at = 0;
    var table: Tensor = undefined;
    table.store = &slab;
    table.offset = 0;
    inline for (.{ storage.Dtype.bfloat16, storage.Dtype.float32 }, .{ 4, 2 }) |dtype, lanes| {
        table.dtype = dtype;
        try table.setShape(&.{ 2, 3, 4 });
        var out = table;
        try expect(@as(usize, lanes), takeLanes(&table, &out, 1));
        try expect(@as(usize, 1), takeLanes(&table, &out, 2));
        table.strides[0] = 0;
        try expect(@as(usize, lanes), takeLanes(&table, &out, 1));
        table.strides[1] = 5;
        try expect(@as(usize, 1), takeLanes(&table, &out, 1));
        table.strides[1] = 4;
        table.strides[2] = 2;
        try expect(@as(usize, 1), takeLanes(&table, &out, 1));
        table.strides[2] = 1;
        out.offset = 4;
        try expect(@as(usize, 1), takeLanes(&table, &out, 1));
        out.offset = 0;
        table.offset = 4;
        try expect(@as(usize, 1), takeLanes(&table, &out, 1));
        table.offset = 0;
        table.shape[2] = 3;
        try expect(@as(usize, 1), takeLanes(&table, &out, 1));
    }
}

test "stock packed concat checks every part, odd extents, empty parts and slab offsets" {
    const expect = std.testing.expect;
    var slab: storage.Store = undefined;
    slab.at = 0;
    var a: Tensor = undefined;
    a.store = &slab;
    a.dtype = .float16;
    a.offset = 0;
    try a.setShape(&.{ 2, 3, 4 });
    var b = a;
    var empty = a;
    try empty.setShape(&.{ 2, 0, 4 });
    var out = a;
    try out.setShape(&.{ 2, 9, 4 });
    const parts = [_]*Tensor{ &a, &empty, &b, &a };
    try expect(concatWide(&parts, &out, 1, 4));
    b.offset = 2;
    try expect(!concatWide(&parts, &out, 1, 4));
    b.offset = 0;
    out.offset = 2;
    try expect(!concatWide(&parts, &out, 1, 4));
    out.offset = 0;
    slab.at = 4;
    try expect(!concatWide(&parts, &out, 1, 4));
    slab.at = 0;
    try expect(concatWide(&.{ &a, &b, &a }, &out, 2, 1));
    b.shape[2] = 3;
    try expect(!concatWide(&.{ &a, &b, &a }, &out, 2, 1));
}
