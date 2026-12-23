//! Minimal `tensor_host` root for `test-trellis-*` binaries: exposes only the three names `sushi_trellis`
//! reads (`tensor`, `log`, `io_util`) and checks engine at-rest state after each test without
//! importing `model.zig`, `arch/registry.zig`, or any other domain's test files.
const std = @import("std");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");

var report: [512]u8 = undefined;

fn afterEach() callconv(.c) ?[*:0]const u8 {
    var w = std.Io.Writer.fixed(report[0 .. report.len - 1]);
    var left = tensor.engine.leftByTest(&w, 0, 0);
    if (tensor.fault.armed()) {
        w.writeAll(" the tensor fault injector armed;") catch {};
        tensor.fault.disarm();
        left = true;
    }
    if (tensor.errorPending()) {
        var msg: [200]u8 = undefined;
        w.print(" a tensor error latched ({s});", .{tensor.takeError(&msg) orelse ""}) catch {};
        left = true;
    }
    if (!left) return null;
    const n = w.end;
    report[n] = 0;
    return @ptrCast(report[0..n :0]);
}

comptime {
    @export(&afterEach, .{ .name = "sushi_after_each" });
}

comptime {
    @import("engine_digest_root.zig").exportAlways("");
    if (@import("unit_split.zig").call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportAlways();
}
