//! Pure, MLX-free types and JSON formatting for Server-Level Optional Fast Model resolution.
//!
//! Consumed by:
//! - `model_registry.zig` (`ModelRegistry.resolveFastModel` + `canFitBesideLoadedLocked`)
//! - `models_api.zig` (`GET /props` top-level `fast_model` object)
//! - MCP Board worker endpoints / context compaction callers
const std = @import("std");
const json_text = @import("text/json_text.zig");

/// Effective fast-model resolution mode exposed in `GET /props` and `/api/board/workers`.
pub const FastModelMode = enum {
    /// No fast model configured (`--fast-model` and `server.board.fast_model` both unset);
    /// uses the active/primary loaded model.
    default_primary,
    /// Configured fast model is already `.ready` in `ModelRegistry` (zero extra memory).
    explicit_loaded,
    /// Configured fast model is registered on disk and fits beside currently loaded models
    /// without evicting any loaded model (eligible for lazy autoload).
    explicit_autoloaded,
    /// Configured fast model cannot fit beside currently loaded models without eviction
    /// (or is currently evicting / failed / blocked); falls back to primary without evicting it.
    fallback_no_headroom,
    /// Configured fast model ID is not present in `ModelRegistry`; falls back to primary.
    fallback_not_found,

    pub fn wireName(self: FastModelMode) []const u8 {
        return @tagName(self);
    }
};

/// Result of resolving which model should handle background fast-model work (e.g. compaction).
pub const FastModelResolution = struct {
    /// Configured fast model ID (`--fast-model` > `server.board.fast_model`), or null if unset.
    configured: ?[]const u8 = null,
    /// Effective model ID to target (either `configured` or `primary_id`), or null if none available.
    active: ?[]const u8 = null,
    mode: FastModelMode = .default_primary,
};

/// Writes `{"configured":...,"active":...,"mode":"..."}` to `w`.
pub fn writeFastModelJson(w: *std.Io.Writer, res: FastModelResolution) std.Io.Writer.Error!void {
    try w.writeAll("{\"configured\":");
    if (res.configured) |c| {
        try w.print("{f}", .{json_text.Str{ .s = c }});
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"active\":");
    if (res.active) |a| {
        try w.print("{f}", .{json_text.Str{ .s = a }});
    } else {
        try w.writeAll("null");
    }
    try w.print(",\"mode\":\"{s}\"}}", .{res.mode.wireName()});
}

/// Renders the leading-comma `GET /props` fragment:
/// `,"fast_model":{"configured":...,"active":...,"mode":"..."}`.
/// Caller owns the returned slice.
pub fn fastModelPropsJson(allocator: std.mem.Allocator, res: FastModelResolution) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    try out.writer.writeAll(",\"fast_model\":");
    try writeFastModelJson(&out.writer, res);
    return out.toOwnedSlice();
}

// ── Unit Tests ──

const testing = std.testing;

test "fast_model: fastModelPropsJson serializes all 5 modes and escapes IDs cleanly" {
    const cases = [_]struct {
        res: FastModelResolution,
        want: []const u8,
    }{
        .{
            .res = .{ .configured = null, .active = "Primary-Model", .mode = .default_primary },
            .want = ",\"fast_model\":{\"configured\":null,\"active\":\"Primary-Model\",\"mode\":\"default_primary\"}",
        },
        .{
            .res = .{ .configured = null, .active = null, .mode = .default_primary },
            .want = ",\"fast_model\":{\"configured\":null,\"active\":null,\"mode\":\"default_primary\"}",
        },
        .{
            .res = .{ .configured = "Small-4bpw", .active = "Small-4bpw", .mode = .explicit_loaded },
            .want = ",\"fast_model\":{\"configured\":\"Small-4bpw\",\"active\":\"Small-4bpw\",\"mode\":\"explicit_loaded\"}",
        },
        .{
            .res = .{ .configured = "Small-4bpw", .active = "Small-4bpw", .mode = .explicit_autoloaded },
            .want = ",\"fast_model\":{\"configured\":\"Small-4bpw\",\"active\":\"Small-4bpw\",\"mode\":\"explicit_autoloaded\"}",
        },
        .{
            .res = .{ .configured = "Large-Fast", .active = "Primary-Model", .mode = .fallback_no_headroom },
            .want = ",\"fast_model\":{\"configured\":\"Large-Fast\",\"active\":\"Primary-Model\",\"mode\":\"fallback_no_headroom\"}",
        },
        .{
            .res = .{ .configured = "org/missing\"id", .active = "Primary-Model", .mode = .fallback_not_found },
            .want = ",\"fast_model\":{\"configured\":\"org/missing\\\"id\",\"active\":\"Primary-Model\",\"mode\":\"fallback_not_found\"}",
        },
    };
    for (cases) |c| {
        const got = try fastModelPropsJson(testing.allocator, c.res);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(c.want, got);
    }
}
