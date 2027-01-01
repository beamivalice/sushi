//! Pure leaf specification for regular (`T=1`, non-looped) `--lora <dir>` launch options.
//!
//! Kept 100% free of tensor, model, arch, and mutable module-global state so it can sit inside
//! `shared_cells.o` (`runtime_cells.zig`), `cli_flags.zig`, `kld_abi.zig`, `offline_opts.zig`,
//! and `settings_schema.zig` under `-Dunits=true`.
const std = @import("std");
const loop_spec = @import("loop_spec.zig");

pub const LoraSpec = struct {
    dir: ?[]const u8 = null,

    pub fn isRequested(self: LoraSpec) bool {
        return if (self.dir) |d| d.len > 0 else false;
    }
};

/// Parses a `--lora <dir>` directory argument; rejects empty strings.
pub fn parseDir(raw: []const u8) ?[]const u8 {
    if (raw.len == 0) return null;
    return raw;
}

/// Refusal line when `--lora <dir>` is combined with any CLI `--loop*` / `--no-loop` flag.
pub fn comboRefusal(lora: LoraSpec, loop: loop_spec.LoopSpec) ?[]const u8 {
    if (lora.isRequested() and loop.anyFlagGiven()) {
        return "--lora cannot be combined with --loop";
    }
    return null;
}

/// Refusal line when `--mtp-lora <dir>` is combined with any CLI `--loop*` / `--no-loop` flag.
pub fn mtpComboRefusal(mtp_lora: LoraSpec, loop: loop_spec.LoopSpec) ?[]const u8 {
    if (mtp_lora.isRequested() and loop.anyFlagGiven()) {
        return "--mtp-lora cannot be combined with --loop";
    }
    return null;
}

const testing = std.testing;

test "lora_spec: parseDir and comboRefusal vs loop flags" {
    try testing.expect(parseDir("") == null);
    try testing.expectEqualStrings("/tmp/my-lora", parseDir("/tmp/my-lora").?);
    const inactive: LoraSpec = .{};
    try testing.expect(!inactive.isRequested());
    const active: LoraSpec = .{ .dir = "/tmp/my-lora" };
    try testing.expect(active.isRequested());
    try testing.expect(comboRefusal(active, .{}) == null);
    try testing.expectEqualStrings(
        "--lora cannot be combined with --loop",
        comboRefusal(active, .{ .enabled = true, .loop_flag_given = true }).?,
    );
    try testing.expectEqualStrings(
        "--lora cannot be combined with --loop",
        comboRefusal(active, .{ .no_loop = true }).?,
    );
    try testing.expectEqualStrings(
        "--lora cannot be combined with --loop",
        comboRefusal(active, .{ .depth = 2 }).?,
    );
    try testing.expect(mtpComboRefusal(active, .{}) == null);
    try testing.expectEqualStrings(
        "--mtp-lora cannot be combined with --loop",
        mtpComboRefusal(active, .{ .enabled = true, .loop_flag_given = true }).?,
    );
}
