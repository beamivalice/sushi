//! DeepSeek-V4.1 E2E tune architecture adapter (ONE ARCH = ONE FILE).
//!
//! Owned exclusively by Slice 3 (`tune-dsv41-arch`).
//! To drop DSv4.1 from `bento tune`, delete this file and remove its registration line
//! in `root.zig`, `tune_trainer.zig`, and `build.zig`.
const std = @import("std");
const types = @import("tune_types.zig");

pub fn open(a: std.mem.Allocator, io: std.Io, cfg: *const types.TuneConfig) !types.ArchAdapter {
    _ = a;
    _ = io;
    _ = cfg;
    return error.NotImplemented;
}
