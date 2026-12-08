//! Offline Inkling-2 generator CLI: `inkling2-generate <model_dir> <pack_dir> <max_new> <prompt...>`.
//! Prints the generated text on stdout; `inkling2_real.generate` already times on stderr.
const std = @import("std");
const real = @import("inkling2_real.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, a);
    defer it.deinit();
    _ = it.next(); // argv[0]

    const model_dir = it.next() orelse {
        std.debug.print("uso: inkling2-generate <model_dir> <pack_dir> <max_new> <prompt...>\n", .{});
        return error.MissingArgs;
    };
    const pack_dir = it.next() orelse {
        std.debug.print("falta <pack_dir>\n", .{});
        return error.MissingArgs;
    };
    const max_new_str = it.next() orelse {
        std.debug.print("falta <max_new>\n", .{});
        return error.MissingArgs;
    };
    const max_new = std.fmt.parseInt(u32, max_new_str, 10) catch {
        std.debug.print("<max_new> no es un entero: {s}\n", .{max_new_str});
        return error.InvalidMaxNew;
    };
    if (max_new == 0) {
        std.debug.print("<max_new> debe ser > 0\n", .{});
        return error.InvalidMaxNew;
    }

    var prompt = std.ArrayList(u8).empty;
    defer prompt.deinit(a);
    while (it.next()) |arg| {
        if (prompt.items.len > 0) try prompt.append(a, ' ');
        try prompt.appendSlice(a, arg);
    }
    if (prompt.items.len == 0) {
        std.debug.print("falta <prompt...>\n", .{});
        return error.MissingArgs;
    }

    const text = try real.generate(a, model_dir, pack_dir, prompt.items, max_new);
    defer a.free(text);
    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(init.io, &stdout_buf);
    try stdout_w.interface.writeAll(text);
    try stdout_w.interface.flush();
}
