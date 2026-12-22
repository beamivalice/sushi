//! Machine identity read from sysctl.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");

const State = struct {
    buf: [128]u8 = @splat(0),
    len: usize = 0,
    /// 0 = unread, 1 = one thread is reading it, 2 = published.
    state: std.atomic.Value(u8) = .init(0),
};
pub const state_cell = shared_cell.SharedOwned(.shared_cells, State, "chip_brand_state", .{});

/// Cached `machdep.cpu.brand_string` ("Apple M3 Ultra"); empty on failure, and
/// callers then fall to their default row. THE accessor for full SKU identity
/// (cache keys like `round_cost` and per-SKU caps such as MTP depth / block
/// drafter caps); for die count / Ultra-vs-Max class detection, ask
/// `device.current().isUltra()` (`class == .d`). The sysctl runs exactly once.
pub fn chipBrand() []const u8 {
    const st = state_cell.get();
    if (st.state.load(.acquire) != 2) {
        if (st.state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
            st.len = chipBrandString(&st.buf).len;
            st.state.store(2, .release);
        } else {
            while (st.state.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
    }
    return st.buf[0..st.len];
}

fn chipBrandString(buf: []u8) []const u8 {
    var len: usize = buf.len;
    if (std.c.sysctlbyname("machdep.cpu.brand_string", buf.ptr, &len, null, 0) != 0) return "";
    if (len > 0 and buf[len - 1] == 0) len -= 1;
    return buf[0..len];
}
