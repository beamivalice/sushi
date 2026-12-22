//! A kernel arm a load keeps only if its trial on this GPU passes (a matrix-unit kernel against the SIMD one it would
//! replace). Under zero-MLX every GPU stream is the Cooler engine's stream (side 1), so a trial that could not run is
//! the load's error, and verdicts are always stored and read on Cooler side 1 regardless of `engine.isActive()`.
const std = @import("std");
const mlx = @import("tensor.zig");
const expectError = @import("test_expect.zig").expectError;

/// `trial(args)` on stream `s` by the rule above: whether the arm is kept.
pub fn run(s: mlx.mlx_stream, comptime trial: anytype, args: anytype) !bool {
    if (mlx.engine.isStream(s)) return @call(.auto, trial, args);
    const had = mlx.errorPending();
    const ok = @call(.auto, trial, args) catch false;
    if (!ok) mlx.dropLatchedErrorUnless(had);
    return ok;
}

/// The side of stream `s`: always 1 (Cooler) in zero-MLX builds.
pub fn sideOf(_: mlx.mlx_stream) u1 {
    return 1;
}

/// The side arrays are made on now, for a reader inside a forward or preflight with no stream to hand.
/// Always 1 (Cooler) under zero-MLX so verdicts recorded on `gpuStream()` are visible even before `engine.enter()`.
pub fn making() u1 {
    return 1;
}

/// A trial's verdict, once a process for each side.
pub const Verdict = struct {
    sides: [2]std.atomic.Value(u8) = .{ .init(untried), .init(untried) },

    const untried = 0;
    const declined_v = 1;
    const kept_v = 2;

    pub fn tried(self: *const Verdict, side: u1) bool {
        return self.sides[side].load(.acquire) != untried;
    }
    pub fn kept(self: *const Verdict, side: u1) bool {
        return self.sides[side].load(.acquire) == kept_v;
    }
    pub fn declined(self: *const Verdict, side: u1) bool {
        return self.sides[side].load(.acquire) == declined_v;
    }
    pub fn set(self: *Verdict, side: u1, ok: bool) void {
        self.sides[side].store(if (ok) kept_v else declined_v, .release);
    }
    /// Both sides untried again (tests).
    pub fn reset(self: *Verdict) void {
        for (&self.sides) |*v| v.store(untried, .release);
    }
};

const testing = std.testing;

const Fake = struct {
    fn passes() !bool {
        return true;
    }
    fn differs() !bool {
        return false;
    }
    fn cannotRun() !bool {
        mlx.latchError("[test] a trial's launch failed");
        return error.TensorError;
    }
};

test "a trial on the engine's GPU stream fails the load on launch error; making and sideOf agree on Cooler side 1" {
    try mlx.requireGpu();
    const gpu = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(gpu);
    try testing.expectEqual(@as(u1, 1), sideOf(gpu));
    try testing.expectEqual(@as(u1, 1), making());
    try testing.expect(try run(gpu, Fake.passes, .{}));
    try testing.expect(!try run(gpu, Fake.differs, .{}));
    try expectError(error.TensorError, run(gpu, Fake.cannotRun, .{}));
    var said: [128]u8 = undefined;
    try testing.expect(mlx.takeError(&said) != null);

    // A synthetic non-engine stream still declines without leaving a latched error.
    const non_engine: mlx.mlx_stream = .{ .ctx = null };
    try testing.expect(try run(non_engine, Fake.passes, .{}));
    try testing.expect(!try run(non_engine, Fake.differs, .{}));
    try testing.expect(!try run(non_engine, Fake.cannotRun, .{}));
    try testing.expect(!mlx.errorPending());
}

test "a verdict on one side decides nothing for the other" {
    var v: Verdict = .{};
    v.set(0, false);
    try testing.expect(v.declined(0));
    try testing.expect(!v.tried(1));
    v.set(1, true);
    try testing.expect(v.kept(1) and !v.kept(0));
    v.reset();
    try testing.expect(!v.tried(0) and !v.tried(1));
}
