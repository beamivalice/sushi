//! A forward an arch refused for memory partway through a request: the text the client's answer carries. The arch
//! records it on the inference thread before it returns `error.PrefillChunkDoesNotFit`; the slot takes it as it fails.
const shared_cell = @import("shared_cell.zig");

pub const Text = struct {
    buf: [1024]u8 = undefined,
    len: usize = 0,

    pub fn text(self: *const Text) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const last_tls = shared_cell.SharedThreadLocalOwned(.shared_cells, ?Text, "forward_refusal_last", null);

pub fn record(text: []const u8) void {
    var t: Text = .{};
    if (text.len > t.buf.len) @import("log.zig").warn("[engine] a refusal of {d} bytes is past its {d}-byte store: the client reads its start\n", .{ text.len, t.buf.len });
    t.len = @min(text.len, t.buf.len);
    @memcpy(t.buf[0..t.len], text[0..t.len]);
    last_tls.get().* = t;
}

pub fn take() ?Text {
    const slot = last_tls.get();
    defer slot.* = null;
    return slot.*;
}
