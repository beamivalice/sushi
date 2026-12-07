//! Machine identity read from sysctl.

const std = @import("std");

var chip_brand_buf: [128]u8 = undefined;
var chip_brand_len: usize = 0;
/// 0 = unread, 1 = one thread is reading it, 2 = published.
var chip_brand_state = std.atomic.Value(u8).init(0);

/// Cached `machdep.cpu.brand_string` ("Apple M3 Ultra"); empty on failure, and
/// callers then fall to their default row. THE accessor for full SKU identity
/// (cache keys like `round_cost` and per-SKU caps such as MTP depth / DFlash
/// block caps); for die count / Ultra-vs-Max class detection, ask
/// `device.current().isUltra()` (`class == .d`). The sysctl runs exactly once.
pub fn chipBrand() []const u8 {
    if (chip_brand_state.load(.acquire) != 2) {
        if (chip_brand_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
            chip_brand_len = chipBrandString(&chip_brand_buf).len;
            chip_brand_state.store(2, .release);
        } else {
            while (chip_brand_state.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
    }
    return chip_brand_buf[0..chip_brand_len];
}

fn chipBrandString(buf: []u8) []const u8 {
    var len: usize = buf.len;
    if (std.c.sysctlbyname("machdep.cpu.brand_string", buf.ptr, &len, null, 0) != 0) return "";
    if (len > 0 and buf[len - 1] == 0) len -= 1;
    return buf[0..len];
}
