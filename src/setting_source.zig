//! Pure zero-dependency setting provenance (`flag > model-settings.json > default`),
//! static prefill-chunk rung constants, and `--config-overrides` storage.
//! Leaf module: never imports any sibling module so `kv_quant`, `model_settings`,
//! `server_state`, `disk_placement`, and `scheduler/services` stay acyclic.

const shared_cell = @import("shared_cell.zig");

/// Where a load's value for one key came from. A request's own field outranks all of them.
pub const Source = enum { flag, model_settings, default };

pub fn Setting(comptime T: type) type {
    return struct { value: T, source: Source };
}

/// `flag` null = not given; `file` null = the file says nothing.
pub fn resolve(comptime T: type, flag: ?T, file: ?T, default: T) Setting(T) {
    if (flag) |f| return .{ .value = f, .source = .flag };
    if (file) |s| return .{ .value = s, .source = .model_settings };
    return .{ .value = default, .source = .default };
}

pub fn sourceLabel(source: Source, flag_name: []const u8) []const u8 {
    return switch (source) {
        .flag => flag_name,
        .model_settings => "model-settings.json",
        .default => "default",
    };
}

/// The widths a load's prefill chunk may take, widest first. Every bound of it (`--prefill-chunk-max`,
/// `--prefill-chunk-min`, and their model-settings keys) is one of them, else it is refused by name.
pub const static_chunk_rungs = [_]u32{ 16384, 8192, 4096, 2048, 1024, 512 };
/// `static_chunk_rungs` as a refusal names them.
pub const static_chunk_rungs_text = "512, 1024, 2048, 4096, 8192 or 16384 rows";

pub fn isStaticChunkRung(rows: u64) bool {
    for (static_chunk_rungs) |r| if (rows == r) return true;
    return false;
}

/// Launch-time JSON deep-merged into every `config.json` before it is parsed,
/// set once from `--config-overrides`.
pub const config_overrides_cell = shared_cell.SharedOwned(.shared_cells, ?[]const u8, "setting_source_config_overrides", null);

pub fn setConfigOverrides(raw: ?[]const u8) void {
    config_overrides_cell.get().* = raw;
}

pub fn getConfigOverrides() ?[]const u8 {
    return config_overrides_cell.get().*;
}
