//! Lightweight cross-unit ABI types shared between `host_http.o` (`src/server.zig`) and
//! `server_api_{infer,admin}.o` (`src/server_api_{infer,admin}_unit.zig`).
//!
//! Deliberately imports ONLY leaf/shared server modules — NEVER `settings_api.zig`,
//! `responses_api.zig`, `models_api.zig`, `chat_completions.zig`, `anthropic.zig`,
//! `gemini_api.zig`, `webui.zig`, or `webui_generated`.
const std = @import("std");
const err_name = @import("err_name.zig");
const http_conn = @import("http_conn.zig");
const internal_mode = @import("internal_mode.zig");
const model_registry_mod = @import("model_registry.zig");

pub const Conn = http_conn.Conn;
pub const LoadedModel = model_registry_mod.LoadedModel;

pub const HoldFn = *const fn (std.mem.Allocator, *Conn, []const u8) anyerror!?*LoadedModel;
pub const ReleaseFn = *const fn (*LoadedModel) void;

/// Cross-unit error-name-safe C-ABI callback for acquiring a WebSocket turn's model.
pub const HoldCAbiFn = *const fn (
    *const std.mem.Allocator,
    *Conn,
    [*]const u8,
    usize,
    *?*LoadedModel,
    *[*]const u8,
    *usize,
) callconv(.c) bool;

/// Cross-unit C-ABI callback for releasing a WebSocket turn's model.
pub const ReleaseCAbiFn = *const fn (*LoadedModel) callconv(.c) void;

/// How a WebSocket turn gets its model, as its HTTP twin does: `hold` routes and holds the turn's `model`, or sends
/// the turn's refusal and gives null; `release` ends the hold when the turn ends.
///
/// Cross-unit callers (`server.zig` -> `server_api.o`) construct this via `cAbiTurnModels(...)` so
/// errors returned by `hold` marshal by `@errorName` (`err_name.format` / `err_name.toError`)
/// instead of raw unit-local `anyerror` IDs.
pub const TurnModels = struct {
    controller: ?*internal_mode.InternalModeController = null,
    hold: ?HoldFn = null,
    release: ?ReleaseFn = null,
    hold_c: ?HoldCAbiFn = null,
    release_c: ?ReleaseCAbiFn = null,

    pub fn acquire(self: TurnModels, allocator: std.mem.Allocator, stream: *Conn, model_id: []const u8) anyerror!?*LoadedModel {
        if (self.hold_c) |f| {
            var out: ?*LoadedModel = null;
            var e_ptr: [*]const u8 = "";
            var e_len: usize = 0;
            if (!f(&allocator, stream, model_id.ptr, model_id.len, &out, &e_ptr, &e_len)) {
                return err_name.toError(e_ptr[0..e_len]);
            }
            return out;
        }
        return self.hold.?(allocator, stream, model_id);
    }

    pub fn drop(self: TurnModels, lm: *LoadedModel) void {
        if (self.release_c) |f| {
            f(lm);
            return;
        }
        self.release.?(lm);
    }
};

/// Wraps comptime `hold_fn` and `release_fn` into a cross-unit-safe `TurnModels` whose errors
/// marshal by `@errorName`.
pub fn cAbiTurnModels(
    comptime hold_fn: fn (std.mem.Allocator, *Conn, []const u8) anyerror!?*LoadedModel,
    comptime release_fn: fn (*LoadedModel) void,
    controller: ?*internal_mode.InternalModeController,
) TurnModels {
    const Wrapper = struct {
        fn holdC(
            alloc_ptr: *const std.mem.Allocator,
            stream: *Conn,
            id_ptr: [*]const u8,
            id_len: usize,
            out: *?*LoadedModel,
            err_ptr: *[*]const u8,
            err_len: *usize,
        ) callconv(.c) bool {
            const guard = stream.rebindLocalIo();
            defer guard.restore();
            out.* = hold_fn(alloc_ptr.*, stream, id_ptr[0..id_len]) catch |e| {
                const ename = err_name.format(e);
                err_ptr.* = ename.ptr;
                err_len.* = ename.len;
                return false;
            };
            return true;
        }

        fn releaseC(lm: *LoadedModel) callconv(.c) void {
            release_fn(lm);
        }
    };
    return .{
        .controller = controller,
        .hold_c = &Wrapper.holdC,
        .release_c = &Wrapper.releaseC,
    };
}

/// Comptime assertion that two struct types have identical size, alignment, field count,
/// field names, field offsets, and field sizes/alignments.
pub fn assertIdenticalLayout(comptime A: type, comptime B: type) void {
    if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) {
        @compileError("server_api_types layout mismatch between " ++ @typeName(A) ++ " and " ++ @typeName(B));
    }
    const ai = @typeInfo(A).@"struct";
    const bi = @typeInfo(B).@"struct";
    if (ai.field_names.len != bi.field_names.len) {
        @compileError("server_api_types field count mismatch between " ++ @typeName(A) ++ " and " ++ @typeName(B));
    }
    inline for (ai.field_names, ai.field_types, bi.field_names, bi.field_types) |a_name, a_type, b_name, b_type| {
        if (!std.mem.eql(u8, a_name, b_name)) {
            @compileError("server_api_types field name mismatch: " ++ a_name ++ " vs " ++ b_name);
        }
        if (@offsetOf(A, a_name) != @offsetOf(B, b_name) or
            @sizeOf(a_type) != @sizeOf(b_type) or
            @alignOf(a_type) != @alignOf(b_type))
        {
            @compileError("server_api_types field layout mismatch on " ++ a_name);
        }
    }
}
