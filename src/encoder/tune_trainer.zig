//! Model-agnostic `bento tune` training loop, arch registry, and sub-modes (`run`/`preflight`/`probe`/`write`).
//! Owned exclusively by Slice 4 (`tune-driver-cli`).
const std = @import("std");
const types = @import("tune_types.zig");
const source = @import("source.zig");

pub const ArchEntry = struct {
    arch: source.Arch,
    open: *const fn (a: std.mem.Allocator, io: std.Io, cfg: *const types.TuneConfig) anyerror!types.ArchAdapter,
};

/// Single-line per-architecture registration table.
pub const arch_registry = [_]ArchEntry{
    .{ .arch = .deepseek_v41, .open = @import("tune_dsv41.zig").open },
};

pub fn run(a: std.mem.Allocator, io: std.Io, cfg: *const types.TuneConfig) !void {
    _ = a;
    _ = io;
    _ = cfg;
    return error.NotImplemented;
}
