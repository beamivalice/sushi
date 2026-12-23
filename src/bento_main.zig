//! `bento`: standalone, zero-MLX Zig+Metal model converter (`pack`, `quant`, `dequant`, `verify`, `fold`, `vision`).
//!
//! Links zero `libmlxc`, zero `libmlx`, and zero `libc++`.
//! Supports both monolithic `-Dunits=false` and shared-object `-Dunits=true` (linking thin
//! `bento_main` + `bento.o` + shared `{cooler, exl3, qwen4, dsv41}.o`).
pub const sushi_unit = .link;

const std = @import("std");
const host = @import("bento_host");
pub const unit_split = if (@hasDecl(host, "unit_split")) host.unit_split else struct {
    pub const units_enabled: bool = false;
};
pub const text_chat_backend = if (@hasDecl(host, "text_chat_backend")) host.text_chat_backend else struct {};
pub const kv_cache_io_backend = if (@hasDecl(host, "kv_cache_io_backend")) host.kv_cache_io_backend else struct {};
pub const expert_io_tp_backend = if (@hasDecl(host, "expert_io_tp_backend")) host.expert_io_tp_backend else struct {};
const bento_cli = if (@hasDecl(host, "bento_cli")) host.bento_cli else @import("sushi_bento").cli;
const device = @import("sushi_device");
const version_options = @import("version_options");

// Keep frame-pointer unwinding active under `-Dstrip=true` (aarch64-macos ABI preserves x29 with zero DWARF).
pub const std_options: std.Options = .{
    .allow_stack_tracing = true,
};

comptime {
    host.engine_digest_abi.exportProvider(@import("engine_digest"), version_options.git_sha);
    host.version_abi.exportProvider(version_options);
    if (@hasDecl(host, "metallib_resolve_root")) host.metallib_resolve_root.exportAlways();
    host.arch_registry_root.exportAlways();
}

fn writeStdout(io: std.Io, text: []const u8) void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    w.interface.writeAll(text) catch {};
    w.interface.flush() catch {};
}

fn encoderVersion() []const u8 {
    return if (@hasDecl(bento_cli, "versionFn")) bento_cli.versionFn() else bento_cli.version;
}

fn encoderUsage() []const u8 {
    return if (@hasDecl(bento_cli, "usageFn")) bento_cli.usageFn() else bento_cli.USAGE;
}

fn printVersion(io: std.Io) void {
    const git = if (version_options.git_describe.len == 0) "unknown" else version_options.git_describe;
    var buf: [512]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "bento {s}\ngit {s}\nencoder {s}\nengine cooler\n", .{
        version_options.version,
        git,
        encoderVersion(),
    }) catch return;
    writeStdout(io, text);
}

pub fn main(init: std.process.Init) void {
    if (comptime unit_split.units_enabled) {
        const keep_sc = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_shared_cells_keep" });
        const keep_tc = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_text_chat_keep_shared" });
        const keep_cooler = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_cooler_keep_shared" });
        const keep_trellis = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_trellis_keep_shared" });
        const keep_kv = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_kv_cache_io_keep_shared" });
        const keep_exp = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_expert_io_tp_keep_shared" });
        keep_sc();
        keep_tc();
        keep_cooler();
        keep_trellis();
        keep_kv();
        keep_exp();
    }
    defer host.timeline.flush();
    runCli(init) catch |err| {
        host.timeline.flush();
        host.log.err("{s}\n", .{host.cli_error.describe(err)});
        std.process.exit(1);
    };
}

fn runCli(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var args_iter = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args_iter.deinit();
    var args_list: std.ArrayList([]const u8) = .empty;
    defer {
        for (args_list.items) |a| allocator.free(a);
        args_list.deinit(allocator);
    }
    while (args_iter.next()) |arg| {
        try args_list.ensureUnusedCapacity(allocator, 1);
        args_list.appendAssumeCapacity(try allocator.dupe(u8, arg));
    }

    const tail: []const []const u8 = if (args_list.items.len > 1) args_list.items[1..] else &.{};
    if (tail.len == 0 or std.mem.eql(u8, tail[0], "--help") or std.mem.eql(u8, tail[0], "-h")) {
        writeStdout(io, encoderUsage());
        return;
    }
    if (std.mem.eql(u8, tail[0], "--version") or std.mem.eql(u8, tail[0], "-V")) {
        printVersion(io);
        return;
    }

    if (!bento_cli.skipsMetalBoot(tail)) {
        if (std.c.getenv("HOME")) |home| {
            host.pipeline_manifest.setRootFromHome(std.mem.span(home)) catch |e|
                host.log.warn("no pipeline manifest root: {s}\n", .{@errorName(e)});
        }
        host.arch_config.warmEnvCaches();
        // Pure Cooler/Metal device probe — zero MLX calls, zero poison-latch.
        _ = host.tensor.engine.matrixUnits();
        _ = device.current();
    }

    try bento_cli.cmdConvert(allocator, io, tail);
}
