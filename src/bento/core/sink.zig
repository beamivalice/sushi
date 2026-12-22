//! Cross-unit progress callback (`Sink` / `CabiSink`) and shared STQ code-source enum (`Codes`)
//! used by `cli.zig`, `pipeline/stq_driver.zig`, and per-arch `bento_<arch>.o` units.
//!
//! `CabiSink` uses `callconv(.c)` with explicit `(ptr, len)` so Zig-ABI function pointers never
//! cross `.o` compilation-unit boundaries.

pub const Sink = struct {
    ctx: ?*anyopaque = null,
    write: *const fn (?*anyopaque, []const u8) void,
};

pub const CabiSink = struct {
    ctx: ?*anyopaque = null,
    write: *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) void,
};

/// Caller-side adapter converting a Zig `Sink` into a `callconv(.c)` `CabiSink`.
pub const Adapter = struct {
    sink: Sink = undefined,

    pub fn bind(self: *Adapter, sink: ?Sink) ?CabiSink {
        const s = sink orelse return null;
        self.sink = s;
        return .{ .ctx = self, .write = writeCabi };
    }

    fn writeCabi(raw: ?*anyopaque, ptr: [*]const u8, len: usize) callconv(.c) void {
        const self: *const Adapter = @ptrCast(@alignCast(raw.?));
        self.sink.write(self.sink.ctx, ptr[0..len]);
    }
};

/// Callee-side bridge converting a `callconv(.c)` `CabiSink` back into a local Zig `Sink`.
pub const Bridge = struct {
    cabi: CabiSink = undefined,

    pub fn bind(self: *Bridge, cabi: ?CabiSink) ?Sink {
        const c = cabi orelse return null;
        self.cabi = c;
        return .{ .ctx = self, .write = writeLocal };
    }

    fn writeLocal(raw: ?*anyopaque, line: []const u8) void {
        const self: *const Bridge = @ptrCast(@alignCast(raw.?));
        self.cabi.write(self.cabi.ctx, line.ptr, line.len);
    }
};

pub const Codes = enum {
    synthetic,
    identity_hessian,
    capture,

    /// The `hessian` stamp of the pack's banks.
    pub fn hessian(self: Codes) []const u8 {
        return switch (self) {
            .synthetic => "none",
            .identity_hessian => "identity",
            .capture => "capture",
        };
    }
};
