//! `bento`: standalone, zero-MLX Zig+Metal model converter (`exl3`, `stq`, `vision-affine8`).
//!
//! Accepts both `bento <subcmd> ...` and `bento convert <subcmd> ...`.
//! Links zero `libmlxc`, zero `libmlx`, and zero `libc++`.
const std = @import("std");
const host = @import("bento_host");
const encoder_cli = @import("sushi_encoder").cli;
const device = @import("sushi_device");
const version_options = @import("version_options");

// Keep frame-pointer unwinding active under `-Dstrip=true` (aarch64-macos ABI preserves x29 with zero DWARF).
pub const std_options: std.Options = .{
    .allow_stack_tracing = true,
};

const bento_usage_header =
    \\bento — standalone zero-MLX Zig+Metal converter for Sushi packs
    \\
    \\  bento <subcommand> [options]          (exl3, stq, vision-affine8)
    \\  bento convert <subcommand> [options]  (compatibility alias for `sushi convert`)
    \\  bento --version                       print version info
    \\  bento --help                          print this text
    \\
    \\
;

fn writeStdout(io: std.Io, text: []const u8) void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    w.interface.writeAll(text) catch {};
    w.interface.flush() catch {};
}

fn printHelp(io: std.Io) void {
    writeStdout(io, bento_usage_header);
    writeStdout(io, encoder_cli.USAGE);
}

fn printVersion(io: std.Io) void {
    const git = if (version_options.git_describe.len == 0) "unknown" else version_options.git_describe;
    var buf: [512]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "bento {s}\ngit {s}\nencoder {s}\nmlx none\n", .{
        version_options.version,
        git,
        encoder_cli.version,
    }) catch return;
    writeStdout(io, text);
}

fn skipsMetalBoot(args: []const []const u8) bool {
    if (args.len == 0) return true;
    if (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) return true;
    if (args.len > 1 and (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h"))) return true;
    return false;
}

pub fn main(init: std.process.Init) void {
    runCli(init) catch |err| {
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
    const convert_args = switch (encoder_cli.normalizeBentoArgs(tail)) {
        .print_help => {
            printHelp(io);
            return;
        },
        .print_version => {
            printVersion(io);
            return;
        },
        .run_convert => |rest| rest,
    };

    if (!skipsMetalBoot(convert_args)) {
        if (std.c.getenv("HOME")) |home| {
            host.pipeline_manifest.setRootFromHome(std.mem.span(home)) catch |e|
                host.log.warn("no pipeline manifest root: {s}\n", .{@errorName(e)});
        }
        host.arch_config.warmEnvCaches();
        // Pure Cooler/Metal device probe — zero MLX calls, zero poison-latch.
        _ = host.mlx.engine.matrixUnits();
        _ = device.current();
    }

    try encoder_cli.cmdConvert(allocator, io, convert_args);
}
