//! The mlx-c entry points as the engine answers them: `mlx.zig` sends a call here when its stream is the engine's or
//! an array it takes is a tensor of ours. Names and signatures are mlx-c's; an op the engine lacks is refused by
//! name, never passed on.

const std = @import("std");
const log = @import("../log.zig");
const mlx = @import("../tensor.zig");
const metal = @import("../metal.zig");
const core = @import("core.zig");
const timeline = @import("../timeline_trace.zig");
const pool_class = @import("pool_class.zig");
const ops = @import("ops.zig");
pub const kernel = @import("kernel.zig");
const custom = @import("metallib_custom.zig");
const resolve_abi = @import("../metallib_resolve_abi.zig");
const metal_compose = @import("../metal_compose.zig");
const stock = @import("stock.zig");
const sorting = @import("sort.zig");
const scan = @import("scan.zig");
const dtype_rule = @import("dtype_rule.zig");
const random = @import("random.zig");
const quantized = @import("quantized.zig");
const gather_mm = @import("gather_mm.zig");
pub const attention = @import("attention.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");
const pool_mod = @import("pool.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const V = mlx.mlx_vector_array;
const Tensor = core.Tensor;
const gpa = std.heap.c_allocator;

// ── The engine's scope ──
// `enabled`, `active`, the holds, and the seal are written in this file alone (lint rule `scope-state`):
// a span that moves one gives back what it found (`Scope`, `Makers`, `Turn`, `Seal`), on every path.

/// Always on: Sushi runs exclusively on Sushi Cooler.
pub var enabled: bool = true;

pub fn enable() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_enable", @TypeOf(enable), .{});
    enabled = true;
}

pub fn isEnabled() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_isEnabled", @TypeOf(isEnabled), .{});
    return enabled;
}

pub fn setEnabled(on: bool) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_setEnabled", @TypeOf(setEnabled), .{on});
    const prev = enabled;
    enabled = on;
    return prev;
}

pub fn isActive() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_isActive", @TypeOf(isActive), .{});
    return active;
}

pub fn ownWeights() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_ownWeights", @TypeOf(ownWeights), .{});
    return own_weights;
}

pub fn setOwnWeights(on: bool) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_setOwnWeights", @TypeOf(setOwnWeights), .{on});
    own_weights = on;
}

pub fn refusalCount() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_refusalCount", @TypeOf(refusalCount), .{});
    return refusals;
}

/// The counter page a counted launch's last output is (`kernelApplyCounted`), and its leading counters.
pub const counter_page_words = core.counter_page_words;
pub const counter_words = core.counter_words;

/// The restriction behind the last refusal, read and cleared; the failure that reports it names it once.
pub const takeRefusal = core.takeRefusal;
/// Records the restriction behind a refusal a caller outside `src/tensor/` is about to return.
pub const setRefusal = core.setRefusal;
/// Aborts an execution a failed tick left open; a short label when one leaked, null when clean or suspended.
pub const recoverTickState = core.recoverTickState;
/// The session's mode for a log line: `"off"`, `"record"`, `"narrow"` or `"wide"`.
pub const sessionModeName = core.sessionModeName;

/// On while a forward of ours runs: the makers that take no stream and no array (a host array, a vector, a kernel
/// config) make engine objects. Private so callers outside `src/tensor/route.zig` use `isActive()` across unit splits.
var active: bool = false;

/// The makers that take no stream make the engine's objects (`own`) or MLX's from here to `Makers.end`, whatever the
/// scope around: a forward of ours inside a turn of MLX's, or a read of MLX's own arrays inside a forward of ours.
pub fn makers(own: bool) Makers {
    if (comptime split.call_cooler_extern) {
        return cooler_call.callTyped("route_makers", @TypeOf(makers), .{own});
    }
    const was = active;
    active = own;
    return .{ .was = was };
}

pub const Makers = struct {
    was: bool,

    pub fn end(self: Makers) void {
        if (comptime split.call_cooler_extern) {
            cooler_call.callTyped("route_Makers_end", @TypeOf(end), .{self});
            return;
        }
        active = self.was;
    }
};

/// Host arrays and vectors made between `enter` and `Scope.end` are the engine's when `s` is its stream, and make no
/// call into MLX. On any other stream it changes nothing.
pub fn enter(s: S) Scope {
    if (comptime split.call_cooler_extern) {
        const sc = cooler_call.callTyped("route_enter", @TypeOf(enter), .{s});
        return sc;
    }
    const own = core.isStream(s);
    const was = active;
    if (own) active = true;
    return .{ .own = own, .was = was, .held = holds > 0 };
}

pub const Scope = struct {
    own: bool,
    was: bool,
    held: bool,

    pub fn end(self: Scope) void {
        if (comptime split.call_cooler_extern) {
            cooler_call.callTyped("route_Scope_end", @TypeOf(end), .{self});
            return;
        }
        if (!self.own) return;
        // The last hold may have gone inside the scope (the model's unload): the engine's scope went with it.
        active = self.was and !(self.held and holds == 0);
    }
};

var holds: u32 = 0;

/// A load that is the engine's alone holds the engine's scope open from its first tensor to its unload: every host
/// array and vector made for it is the engine's, and an op on an MLX stream is refused by name.
pub fn hold() void {
    if (comptime split.call_cooler_extern) {
        cooler_call.callTyped("route_hold", @TypeOf(hold), .{});
        return;
    }
    // A hold is the engine's own load: the engine exists from the first one on.
    enabled = true;
    holds += 1;
    active = true;
}

pub fn unhold() void {
    if (comptime split.call_cooler_extern) {
        cooler_call.callTyped("route_unhold", @TypeOf(unhold), .{});
        return;
    }
    holds -= 1;
    if (holds != 0) return;
    active = false;
    // A seal is a load's: with no load of the engine's left, the next one's pipelines are its own warm, not late.
    core.sealed = false;
}

pub fn holding() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_holding", @TypeOf(holding), .{});
    return holds > 0;
}

pub fn holdCount() u32 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_holdCount", @TypeOf(holdCount), .{});
    return holds;
}

pub fn turnIdle() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_turnIdle", @TypeOf(turnIdle), .{});
    return depth == 0 and turn_slot == null;
}

/// Test builds, after each test (`scripts/test_runner.zig`): what the engine was left holding, written to `w`, with
/// its turns, scope and seal put back at rest; the holds stay for the caller to end (`arch_handle.engineHoldEnd`).
/// `kept`: the holds of the loads a run step keeps across tests (`test_rest.held`), which are not left.
/// `kept_lights`: how many of those kept loads sealed without a warm (`test_skip_warm`).
pub fn leftByTest(w: *std.Io.Writer, kept: u32, kept_lights: usize) bool {
    if (comptime split.call_cooler_extern) {
        const res = cooler_call.callTyped("route_leftByTest", @TypeOf(leftByTest), .{ w, kept, kept_lights });
        return res;
    }
    var left = false;
    if (holds > kept) {
        w.print(" {d} Sushi Cooler hold(s) open;", .{holds - kept}) catch {};
        left = true;
    }
    if (depth > 0) {
        w.print(" {d} turn(s) open;", .{depth}) catch {};
        depth = 0;
        left = true;
    }
    if (active and holds == 0) {
        w.writeAll(" a forward scope open;") catch {};
        active = false;
        left = true;
    }
    // A model a run step holds across tests keeps its cap installed between turns.
    if (turn_slot != null or (kept == 0 and budget_slot != null and budget_slot != &no_model)) {
        w.writeAll(" a model's budget slot still in force;") catch {};
        left = true;
    }
    turn_slot = null;
    budget_slot = null;
    if (core.sealed and holds == 0) {
        w.writeAll(" the engine sealed with no model loaded;") catch {};
        core.sealed = false;
        left = true;
    }
    if (own_weights) {
        w.writeAll(" own_weights set;") catch {};
        own_weights = false;
        left = true;
    }
    if (core.poolGate() != .open) {
        w.writeAll(" the pool's gate closed;") catch {};
        core.gatePool(.open);
        left = true;
    }
    if (core.fault.armed()) {
        w.writeAll(" the pool fault injector armed;") catch {};
        core.fault.disarm();
        left = true;
    }
    const leaked_lights = core.takeLeakedWarmSkipped(kept_lights);
    if (leaked_lights > 0) {
        w.print(" {d} warm-skipped load(s) open;", .{leaked_lights}) catch {};
        left = true;
    }
    if (core.dry_makes) {
        w.writeAll(" core.dry_makes set;") catch {};
        core.dry_makes = false;
        left = true;
    }
    if (core.isSuspended()) {
        w.writeAll(" an execution left suspended;") catch {};
        core.resetSuspendedForTest();
        left = true;
    }
    if (core.isKvOffloadActive()) {
        w.writeAll(" kv_offload_active left set;") catch {};
        core.resetKvOffloadForTest();
        left = true;
    }
    if (core.hasExternalEventAbort()) {
        w.writeAll(" an external event abort hook left registered;") catch {};
        core.setExternalEventAbort(null);
        left = true;
    }
    if (core.takeLateUnallowed()) |late| {
        w.print(" {d} pipeline(s) compiled after the seal, the first {s} (a warm that misses it, or `allowLatePipelines`);", .{ late.count, late.first() }) catch {};
        left = true;
    }
    return left;
}

/// The inference thread turns to work for one model, a load of which is the engine's (`own`) or not. While a load
/// holds, the engine's scope is for the engine's own models alone: a turn to any other model steps out for its span,
/// and `end` gives back what the turn found. In a process no load holds, a turn is nothing.
pub fn turnTo(own: bool) Turn {
    if (comptime split.call_cooler_extern) {
        const t = cooler_call.callTyped("route_turnTo", @TypeOf(turnTo), .{own});
        return t;
    }
    return turnToModel(own, null);
}

/// A model's cap: the bytes it last installed (null: none), and whether a wide forward installed them, which the
/// model's next narrow forward lifts (`budgetWide`, `liftWide`); and the pool's gate in force for its turns
/// (`core.closePool`), which a load that plans its phases closes at its seal.
pub const BudgetSlot = struct { cap: ?u64 = null, wide: bool = false, gate: core.PoolGate = .open };

/// The budget slot of the Cooler model whose turn it is (null: MLX's side, or the engine's work of no model): each
/// model keeps the cap it last installed, so its work never runs under the cap another left.
var turn_slot: ?*BudgetSlot = null;
/// The owner of the cap in force: a model's slot, `no_model` for a cap of work with no model (a load), null for none.
var budget_slot: ?*BudgetSlot = null;
var no_model: BudgetSlot = .{};

/// What each open turn found, innermost last: the model slot whose turn it was, and the owner of the cap then in
/// force, which its `end` gives back. Engine-owned, so a model that goes is scrubbed from every turn still open
/// (`forgetSlot`).
const Frame = struct { turn: ?*BudgetSlot, found: ?*BudgetSlot, gate: core.PoolGate };
var frames: [32]Frame = undefined;
var depth: usize = 0;

/// `turnTo` for one model's work (`slot`, its budget slot; null for work of no model). On the engine's side the cap
/// in force becomes the model's: the bytes it last installed, over what the pool asks now, or none when it installed
/// none. A turn of no model (MLX's side, or the engine's work of no model) runs under no cap: the work of several
/// models in it never runs under the cap one of them, or another, left. A turn inside another gives that turn's cap
/// back at its end; at the top level the cap stays, for the next turn to install its own. The pool's gate is the
/// model's (`BudgetSlot.gate`), open for a turn of no model, and every turn's end gives back the gate it found.
pub fn turnToModel(own: bool, slot: ?*BudgetSlot) Turn {
    if (comptime split.call_cooler_extern) {
        const t = cooler_call.callTyped("route_turnToModel", @TypeOf(turnToModel), .{ own, slot });
        return t;
    }
    if (holds == 0) return .{};
    if (depth == frames.len) @panic("engine: turns nested past 32");
    frames[depth] = .{ .turn = turn_slot, .found = budget_slot, .gate = core.poolGate() };
    depth += 1;
    const was: Turn = .{ .took = true, .active = active };
    turn_slot = if (own) slot else null;
    installCap(turn_slot);
    core.gatePool(if (turn_slot) |t| t.gate else .open);
    active = own;
    return was;
}

/// The cap of `owner` goes in force (null, or a slot with none: no cap). A cap that replaces another's ends the open
/// pass first: the free buffers it still binds are the other's scratch, which no trim could give back under this
/// cap. A lift trims nothing, and from no cap a pass already handed over is waited for only as far as the trim needs
/// it, so neither waits on a pass the GPU still runs.
fn installCap(owner: ?*BudgetSlot) void {
    if (owner != null and owner == budget_slot) return;
    const from = budget_slot;
    budget_slot = owner;
    const bytes = (if (owner) |o| o.cap else null) orelse {
        if (!capInForce()) return;
        if (core.openDispatches() > 0) core.close();
        core.budget(std.math.maxInt(u64)) catch |e| log.warn("[engine] pool: the cap in force was not lifted at a turn: {s}\n", .{@errorName(e)});
        return;
    };
    if (from != null or core.openDispatches() > 0) core.close();
    core.budget(bytes) catch |e| log.warn("[engine] pool: the model's cap of {d} MB was not installed at its turn: {s}\n", .{ bytes >> 20, @errorName(e) });
}

/// Whether the pool runs under a cap (a lifted cap is the largest one).
fn capInForce() bool {
    const limit = core.poolLimit() orelse return false;
    return limit != std.math.maxInt(u64);
}

/// A model that goes: no turn, open or to come, and no cap in force keeps its slot.
pub fn forgetSlot(slot: *BudgetSlot) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_forgetSlot", @TypeOf(forgetSlot), .{slot});
    for (frames[0..depth]) |*f| {
        if (f.turn == slot) f.turn = null;
        if (f.found == slot) f.found = null;
    }
    if (turn_slot == slot) turn_slot = null;
    if (budget_slot == slot) budget_slot = null;
}

pub const Turn = struct {
    took: bool = false,
    active: bool = false,

    pub fn end(self: Turn) void {
        if (comptime split.call_cooler_extern) {
            cooler_call.callTyped("route_Turn_end", @TypeOf(end), .{self});
            return;
        }
        if (!self.took) return;
        depth -= 1;
        const found = frames[depth];
        turn_slot = found.turn;
        // The last hold may have gone inside the turn (the model's unload): nothing is given back then.
        if (holds == 0) return;
        core.gatePool(found.gate);
        if (depth > 0) installCap(found.found);
        active = self.active;
    }
};

/// Whether a load's mapped weights are wrapped by the engine instead of MLX (`model.wrapRegion`). Set for the span of
/// a load that runs every forward on the engine: a weight of the engine's lent to MLX is wired a second time.
pub var own_weights: bool = false;

/// The mapping at `ptr` as a tensor of the engine's (`core.wrapMapped`); a null handle, the reason latched, when it
/// cannot be wrapped.
pub fn wrapMapped(ptr: [*]u8, dims: []const c_int, dtype: mlx.mlx_dtype, payload: ?*anyopaque, release: core.MappedRelease) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_wrapMapped", @TypeOf(wrapMapped), .{ ptr, dims, dtype, payload, release });
    const t = core.wrapMapped(ptr, dtype, dims, payload, release) catch |e| {
        _ = fail("wrap_mapped", e);
        return .{};
    };
    return core.handle(t);
}

/// Like `wrapMapped`, for pages already backed by another Metal buffer (`core.wrapMappedAliased`); a null handle, the
/// reason latched, when it cannot be wrapped.
pub fn wrapMappedAliased(ptr: [*]u8, dims: []const c_int, dtype: mlx.mlx_dtype, payload: ?*anyopaque, release: core.MappedRelease) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_wrapMappedAliased", @TypeOf(wrapMappedAliased), .{ ptr, dims, dtype, payload, release });
    const t = core.wrapMappedAliased(ptr, dtype, dims, payload, release) catch |e| {
        _ = fail("wrap_mapped_aliased", e);
        return .{};
    };
    return core.handle(t);
}

/// Like `wrapMapped`, for streaming `PageSlab` mappings whose bytes may be filled under `fill_marks`.
pub fn wrapMappedFillable(ptr: [*]u8, dims: []const c_int, dtype: mlx.mlx_dtype, payload: ?*anyopaque, release: core.MappedRelease) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_wrapMappedFillable", @TypeOf(wrapMappedFillable), .{ ptr, dims, dtype, payload, release });
    const t = core.wrapMappedFillable(ptr, dtype, dims, payload, release) catch |e| {
        _ = fail("wrap_mapped_fillable", e);
        return .{};
    };
    return core.handle(t);
}

/// Like `wrapMappedAliased`, for streaming `PageSlab` mappings whose bytes may be filled under `fill_marks`.
pub fn wrapMappedAliasedFillable(ptr: [*]u8, dims: []const c_int, dtype: mlx.mlx_dtype, payload: ?*anyopaque, release: core.MappedRelease) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_wrapMappedAliasedFillable", @TypeOf(wrapMappedAliasedFillable), .{ ptr, dims, dtype, payload, release });
    const t = core.wrapMappedAliasedFillable(ptr, dtype, dims, payload, release) catch |e| {
        _ = fail("wrap_mapped_aliased_fillable", e);
        return .{};
    };
    return core.handle(t);
}

/// `core.wrapOwned`: a state owner's mapping, written in place while it is sole; a null handle, the reason latched, when
/// it cannot be wrapped.
pub fn wrapOwned(ptr: [*]u8, dims: []const c_int, dtype: mlx.mlx_dtype, payload: ?*anyopaque, release: core.MappedRelease) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_wrapOwned", @TypeOf(wrapOwned), .{ ptr, dims, dtype, payload, release });
    const t = core.wrapOwned(ptr, dtype, dims, payload, release) catch |e| {
        _ = fail("wrap_owned", e);
        return .{};
    };
    return core.handle(t);
}

/// `core.moveToMapped` of tensor `a`; false (the error latched) when the engine refused it.
pub fn moveToMapped(a: A, ptr: [*]u8, len: usize, payload: ?*anyopaque, release: core.MappedRelease) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_moveToMapped", @TypeOf(moveToMapped), .{ a, ptr, len, payload, release });
    core.moveToMapped(core.of(a), ptr, len, payload, release) catch |e| {
        _ = fail("move_to_mapped", e);
        return false;
    };
    return true;
}

pub const Side = enum {
    mlx,
    engine,
    /// An MLX stream while a forward of ours runs: refused, so no op of that forward runs on MLX unseen.
    leak,
};

/// Which side answers a call with these arguments. A stream decides: the engine's is the engine, MLX's is MLX
/// (which takes a tensor of ours as an array over the same bytes). A call without a stream follows its handles.
pub inline fn side(args: anytype) Side {
    if (!isEnabled()) return .mlx;
    inline for (args) |arg| {
        if (@TypeOf(arg) == S) return if (core.isStream(arg)) .engine else if (isActive()) .leak else .mlx;
    }
    inline for (args) |arg| {
        switch (@TypeOf(arg)) {
            A => if (core.isOurs(arg)) return .engine,
            V => if (isVec(arg)) return .engine,
            else => {},
        }
    }
    return .mlx;
}

/// Calls refused by name since the process began: a served request counts none.
pub var refusals: u64 = 0;

/// A call the engine does not answer, by name.
pub fn refuseRuntime(msg: [:0]const u8) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_refuseRuntime", @TypeOf(refuseRuntime), .{msg});
    refusals += 1;
    mlx.latchError(msg);
    return 1;
}

pub fn refuse(comptime name: []const u8, comptime why: []const u8) c_int {
    return refuseRuntime("[engine] " ++ name ++ ": " ++ why);
}

var refusal_trace_env: ?bool = null;

/// `SUSHI_ENGINE_REFUSAL_TRACE`: the stack of every op the engine fails or refuses, to find the call that reached it.
pub fn traceRefusal() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_traceRefusal", @TypeOf(traceRefusal), .{});
    if (@import("../io_util.zig").diagEnvOnCached(&refusal_trace_env, "SUSHI_ENGINE_REFUSAL_TRACE")) std.debug.dumpCurrentStackTrace(.{});
}

pub fn formatWideFull(buf: []u8, what: []const u8, refused: ?core.WideRefusal) std.fmt.BufPrintError![:0]const u8 {
    return if (refused) |r|
        std.fmt.bufPrintSentinel(buf, "[engine] {s}: WideFull: a {s} execution's {s} reached {d} KB past the {d} KB the load's region holds", .{
            what,
            if (r.narrow) "narrow" else "wide",
            if (r.host) "host ring" else "scratch",
            r.asked >> 10,
            r.room >> 10,
        }, 0)
    else
        std.fmt.bufPrintSentinel(buf, "[engine] {s}: WideFull", .{what}, 0);
}

fn fail(what: []const u8, e: anyerror) c_int {
    traceRefusal();
    var buf: [512]u8 = undefined;
    const said = metal.lastError();
    const msg = switch (e) {
        error.ThreadGroupTooLarge => std.fmt.bufPrintSentinel(&buf, "[engine] Thread group size ({d}) is greater than the maximum allowed threads per threadgroup ({d}).", .{ kernel.refused_threads, kernel.refused_limit }, 0),
        error.MetalCompile, error.MetalCommand, error.MetalBuffer => std.fmt.bufPrintSentinel(&buf, "[engine] {s}: {s}: {s}", .{ what, @errorName(e), said[0..@min(said.len, 400)] }, 0),
        error.PoolOverBudget => std.fmt.bufPrintSentinel(&buf, "[engine] {s}: PoolOverBudget: a buffer of {d} KB with {d} MB held for the pool, {d} MB of it asked by tensors in use, under a limit of {d} MB", .{ what, core.refused_budget.wanted >> 10, core.refused_budget.held >> 20, core.refused_budget.asked >> 20, core.refused_budget.limit >> 20 }, 0),
        error.WideFull => formatWideFull(&buf, what, core.refused_wide),
        error.ReadsFillingSlab => std.fmt.bufPrintSentinel(&buf, "[engine] {s}: ReadsFillingSlab: a pass of {d} dispatches binds {d} bytes at 0x{x} while a fill writes {d} bytes at 0x{x}", .{ what, core.refused_fill.dispatches, core.refused_fill.read_len, core.refused_fill.read, core.refused_fill.fill_len, core.refused_fill.fill }, 0),
        error.TensorUnsupported, error.TensorDtype => blk: {
            const why = core.refused_why orelse break :blk std.fmt.bufPrintSentinel(&buf, "[engine] {s}: {s}", .{ what, @errorName(e) }, 0);
            core.refused_why = null;
            refusals += 1;
            break :blk std.fmt.bufPrintSentinel(&buf, "[engine] {s}: {s}: {s}", .{ what, @errorName(e), why }, 0);
        },
        else => std.fmt.bufPrintSentinel(&buf, "[engine] {s}: {s}", .{ what, @errorName(e) }, 0),
    } catch "[engine] error";
    mlx.latchError(msg);
    return 1;
}

fn negativeWidth(comptime what: []const u8) c_int {
    return fail(what, core.refusing("a negative group size or bits", error.TensorUnsupported));
}

/// An optional int of MLX's API as a width, or `default`; null for a negative one, which MLX refuses too.
fn widthOf(o: mlx.mlx_optional_int, default: usize) ?usize {
    return if (o.has_value) std.math.cast(usize, o.value) else default;
}

fn put(res: *A, t: *Tensor) c_int {
    if (res.ctx != null) _ = mlx_array_free(res.*);
    res.* = core.handle(t);
    return 0;
}

fn op1(comptime what: []const u8, res: *A, a: A, f: anytype, extra: anytype) c_int {
    const x = core.take(a) catch |e| return fail(what, e);
    defer core.release(x);
    return put(res, @call(.auto, f, .{x} ++ extra) catch |e| return fail(what, e));
}

fn op2(comptime what: []const u8, res: *A, a: A, b: A, f: anytype, extra: anytype) c_int {
    const x = core.take(a) catch |e| return fail(what, e);
    defer core.release(x);
    const y = core.take(b) catch |e| return fail(what, e);
    defer core.release(y);
    return put(res, @call(.auto, f, .{ x, y } ++ extra) catch |e| return fail(what, e));
}

// ── Arrays ──

pub fn mlx_array_free(a: A) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_array_free", @TypeOf(mlx_array_free), .{a});
    if (core.isOurs(a)) {
        core.release(core.of(a));
        return 0;
    }
    return 0;
}

pub fn mlx_array_set(dst: *A, src: A) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_array_set", @TypeOf(mlx_array_set), .{ dst, src });
    if (!core.isOurs(src)) {
        if (core.isOurs(dst.*)) {
            core.release(core.of(dst.*));
            dst.ctx = null;
        }
        if (src.ctx == null) return 0;
        return fail("array_set", core.refusing("non-Cooler handle in zero-MLX build", error.TensorUnsupported));
    }
    const from = core.ready(src) catch |e| return fail("array_set", e);
    return put(dst, core.share(from) catch |e| return fail("array_set", e));
}

pub fn mlx_array_new_data(host: ?*const anyopaque, dims: [*]const c_int, dim: c_int, dtype: mlx.mlx_dtype) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_array_new_data", @TypeOf(mlx_array_new_data), .{ host, dims, dim, dtype });
    if (dim < 0 or dim > core.max_dims) {
        _ = fail("array_new_data", error.TensorShape);
        return .{};
    }
    const n: usize = @intCast(dim);
    var count: usize = core.itemSize(dtype);
    for (dims[0..n]) |d| {
        if (d < 0) {
            _ = fail("array_new_data", error.TensorShape);
            return .{};
        }
        count = std.math.mul(usize, count, @intCast(d)) catch {
            _ = fail("array_new_data", error.TensorShape);
            return .{};
        };
    }
    const bytes: []const u8 = if (count == 0) &.{} else blk: {
        const ptr = host orelse {
            _ = fail("array_new_data", error.TensorNull);
            return .{};
        };
        break :blk @as([*]const u8, @ptrCast(ptr))[0..count];
    };
    const t = core.fromHost(bytes, dtype, dims[0..n]) catch |e| {
        _ = fail("array_new_data", e);
        return .{};
    };
    return core.handle(t);
}

/// An array of ours over a buffer no pass binds, and its bytes for the caller to fill before any op reads it.
pub fn hostFilled(dtype: mlx.mlx_dtype, dims: []const c_int, bytes: *[]u8) ?A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_hostFilled", @TypeOf(hostFilled), .{ dtype, dims, bytes });
    const t = core.freshHost(dtype, dims) catch |e| {
        _ = fail("host_array", e);
        return null;
    };
    bytes.* = t.store.ptr[0..t.nbytes()];
    return core.handle(t);
}

fn scalar(comptime T: type, value: T, dtype: mlx.mlx_dtype) A {
    const v = value;
    const t = core.fromHost(std.mem.asBytes(&v), dtype, &.{}) catch |e| {
        _ = fail("array_new_scalar", e);
        return .{};
    };
    return core.handle(t);
}

pub fn mlx_array_new_float(val: f32) A {
    return scalar(f32, val, .float32);
}

pub fn mlx_array_new_int(val: c_int) A {
    return scalar(c_int, val, .int32);
}

pub fn mlx_array_new_bool(val: bool) A {
    return scalar(bool, val, .bool_);
}

pub fn ndim(a: A) usize {
    return core.of(a).ndim;
}

pub fn shape(a: A) [*]const c_int {
    return &core.of(a).shape;
}

pub fn size(a: A) usize {
    return core.of(a).size();
}

pub fn dtypeOf(a: A) mlx.mlx_dtype {
    return core.of(a).dtype;
}

pub fn mlx_array_strides(a: A) [*]const usize {
    return &core.of(a).strides;
}

pub fn mlx_array_itemsize(a: A) usize {
    return core.itemSize(core.of(a).dtype);
}

/// Shape slice of any array handle (empty when null).
pub fn arrayShape(a: A) []const c_int {
    if (a.ctx == null or !core.isOurs(a)) return &.{};
    return core.of(a).dims();
}

/// Dtype of any array handle (`.float32` when null).
pub fn arrayDtype(a: A) mlx.mlx_dtype {
    if (a.ctx == null or !core.isOurs(a)) return .float32;
    return core.of(a).dtype;
}

/// Element count of any array handle (0 when null).
pub fn arraySize(a: A) usize {
    if (a.ctx == null or !core.isOurs(a)) return 0;
    return core.of(a).size();
}

/// Whether MLX/engine's error latch is currently set (`mlx.errorPending`).
pub fn errorPending() bool {
    return mlx.errorPending();
}

/// Clears a newly latched error unless `had_error` was already set (`mlx.dropLatchedErrorUnless`).
pub fn dropLatchedErrorUnless(had_error: bool) void {
    mlx.dropLatchedErrorUnless(had_error);
}

/// Total memory refusals across MLX and Cooler (`mlx.memoryRefusals`).
pub fn memoryRefusals() u64 {
    return mlx.memoryRefusals();
}

/// The bytes are there once the pass that last wrote them has run.
pub fn mlx_array_eval(a: A) c_int {
    const t = core.ready(a) catch |e| return fail("array_eval", e);
    _ = core.hostRead(t) catch |e| switch (e) {
        error.NotRowContiguous => core.sync() catch |e2| return fail("array_eval", e2),
        else => return fail("array_eval", e),
    };
    core.evalPoint() catch |e| return fail("array_eval", e);
    return 0;
}

pub fn _mlx_array_is_available(res: *bool, a: A) c_int {
    res.* = core.of(a).pending == null and core.settled(core.of(a));
    return 0;
}

pub fn data(comptime T: type, a: A) ?[*]const T {
    if (comptime split.call_cooler_extern) {
        const ptr = mlx.mlx_array_data_uint8(a) orelse return null;
        return @ptrCast(@alignCast(ptr));
    }
    const t = core.ready(a) catch |e| {
        _ = fail("array_data", e);
        return null;
    };
    const bytes = core.readBytes(t) catch |e| {
        _ = fail("array_data", e);
        return null;
    };
    return @ptrCast(@alignCast(bytes.ptr));
}

pub fn item(comptime T: type, res: *T, a: A) c_int {
    const t = core.ready(a) catch |e| return fail("array_item", e);
    if (t.size() != 1) return fail("array_item", error.TensorShape);
    const bytes = core.readBytes(t) catch |e| return fail("array_item", e);
    if (bytes.len != @sizeOf(T)) return fail("array_item", core.refusing("array_item byte width does not match tensor dtype", error.TensorDtype));
    res.* = std.mem.bytesToValue(T, bytes[0..@sizeOf(T)]);
    return 0;
}

pub fn mlx_array_data_bool(a: A) ?[*]const bool {
    return data(bool, a);
}
pub fn mlx_array_data_float32(a: A) ?[*]const f32 {
    return data(f32, a);
}
pub fn mlx_array_data_float16(a: A) ?[*]const f16 {
    return data(f16, a);
}
pub fn mlx_array_data_bfloat16(a: A) ?[*]const u16 {
    return data(u16, a);
}
pub fn mlx_array_data_int32(a: A) ?[*]const i32 {
    return data(i32, a);
}
pub fn mlx_array_data_uint16(a: A) ?[*]const u16 {
    return data(u16, a);
}
pub fn mlx_array_data_uint32(a: A) ?[*]const u32 {
    return data(u32, a);
}
pub fn mlx_array_data_uint8(a: A) ?[*]const u8 {
    return data(u8, a);
}

/// `a`'s bytes as `T` for a readback that steers no shape (`core.hostResult`): made up in a dry recording.
pub fn hostResultBytes(a: A, below: ?u32) error{HostRead}![]const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_hostResultBytes", @TypeOf(hostResultBytes), .{ a, below });
    // As `data`: a failure is latched by name, the caller's error a host read's.
    const t = core.ready(a) catch |e| {
        _ = fail("array_data", e);
        return error.HostRead;
    };
    return core.hostResult(t, below) catch |e| {
        _ = fail("array_data", e);
        return error.HostRead;
    };
}

pub fn hostResult(comptime T: type, a: A, below: ?u32) error{HostRead}![]const T {
    const bytes = try hostResultBytes(a, below);
    return @alignCast(std.mem.bytesAsSlice(T, bytes));
}

/// `a`'s pending slice update written now (`core.ready`).
pub fn settleNow(a: A) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_settleNow", @TypeOf(settleNow), .{a});
    _ = try core.ready(a);
}

/// Drops any pending slice update on `a`, releasing its update tensor without applying it.
pub fn dropPending(a: A) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_dropPending", @TypeOf(dropPending), .{a});
    if (a.ctx != null and core.isOurs(a)) core.dropPending(core.of(a));
}

pub const dryOn = core.dryOn;
pub const planActive = core.planActive;
pub const arenaActive = core.arenaActive;
pub const isOurs = core.isOurs;
pub const isMapped = core.isMapped;
pub const poolBytes = pool_class.poolBytes;
pub const storePointer = core.storePointer;
pub const storeKey = core.storeKey;
pub const widePhase = core.widePhase;
pub const PoolGate = core.PoolGate;
pub const gatePool = core.gatePool;

/// `a`'s bytes for the host to write, once every pass that binds them has run (`core.hostBytes`).
pub fn hostWritable(a: A) core.Error![]u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_hostWritable", @TypeOf(hostWritable), .{a});
    return core.hostBytes(core.of(a));
}

/// Whether a write into `a`'s bytes lands in place: no other handle reads them (`core.sole`; MLX's donation rule for
/// its own arrays).
pub fn sole(a: A) core.Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_sole", @TypeOf(sole), .{a});
    if (!core.isOurs(a)) return false;
    return core.sole(core.of(a).store);
}

/// Whether `a` has no external holders: `store.refs == 1` when `view` is null or aliases `a`, or
/// `view` shares `a`'s store as a distinct handle and `store.refs == 2`. Returns false if `view`
/// is non-null on a different store so callers syncing a live view with its backing buffer re-sync
/// cleanly without destroying `view` first.
pub fn soleWithView(a: A, view: A) core.Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_soleWithView", @TypeOf(soleWithView), .{ a, view });
    if (view.ctx == null or a.ctx == view.ctx) return sole(a);
    if (!core.isOurs(a) or !core.isOurs(view)) return false;
    const sa = core.of(a).store;
    if (core.of(view).store != sa) return false;
    return core.soleWith(sa, 1);
}

/// The bytes of the store under tensor `a`: the length a mapping that takes its place must have.
pub fn storeLen(a: A) usize {
    return core.of(a).store.len;
}

/// Whether `a` is an engine pool-owned, sole-owner, contiguous, offset-0, tight tensor that can be
/// transferred directly without copying.
pub fn canMoveTight(a: A) bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_canMoveTight", @TypeOf(canMoveTight), .{a});
    if (!core.isOurs(a)) return false;
    const t = core.of(a);
    if (t.pending != null) return false;
    if (t.offset != 0 or !t.rowContiguous()) return false;
    if (t.store.origin != .pool) return false;
    if (t.store.len != @max(t.nbytes(), 1)) return false;
    return core.sole(t.store) catch false;
}
pub const stream = core.stream;
pub const stats = core.stats;
pub const poolLimit = core.poolLimit;
pub const poolTotal = core.poolTotal;
pub const poolFree = core.poolFree;
pub const trimFreeAbove = core.trimFreeAbove;
pub const offledgerPoolKeepBytes = pool_mod.Pool.offledgerPoolKeepBytes;
pub const fault = core.fault;
pub const poison = core.poison;
pub fn poolRefusals() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_poolRefusals", @TypeOf(poolRefusals), .{});
    return core.pool_refusals;
}
pub const poolPeak = core.poolPeak;
pub const resetPoolPeak = core.resetPoolPeak;
pub const poolHeldPeak = core.poolHeldPeak;
pub const logPoolPeakTrace = core.logPoolPeakTrace;

/// The engine's pool keeps no more free bytes than `bytes`, the limit MLX's cache was given beside it.
pub fn setFreeCap(bytes: u64) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_setFreeCap", @TypeOf(setFreeCap), .{bytes});
    core.free_cap = bytes;
}

/// What the pool refused last for its budget (`core.refused_budget`).
pub fn refusedBudget() pool_mod.RefusedBudget {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_refusedBudget", @TypeOf(refusedBudget), .{});
    return core.refused_budget;
}
pub const mappedTotal = core.mappedTotal;
pub const aliasedMappedTotal = core.aliasedMappedTotal;
pub const externalSlabTotal = core.externalSlabTotal;
pub const ExternalSlab = core.ExternalSlab;
pub const ExternalEventAbort = core.ExternalEventAbort;
pub const SharedEvent = core.SharedEvent;
pub const SharedEventListener = core.SharedEventListener;
pub const WaitOutcome = core.WaitOutcome;
pub const newSharedEvent = core.newSharedEvent;
pub const maxBufferLength = core.maxBufferLength;
pub const setKvOffloadActive = core.setKvOffloadActive;
pub const resetKvOffloadForTest = core.resetKvOffloadForTest;
pub const isKvOffloadActive = core.isKvOffloadActive;
pub const setExternalEventAbort = core.setExternalEventAbort;
pub const encodeExternalSignal = core.encodeExternalSignal;
pub const flushEncoderAndWaitEvent = core.flushEncoderAndWaitEvent;
pub const waitExternalEvent = core.waitExternalEvent;
pub const allocExternalSlab = core.allocExternalSlab;
pub const freeExternalSlab = core.freeExternalSlab;

pub fn wrapExternalSlab(slab: *ExternalSlab, offset: usize, dims: []const c_int, dtype: mlx.mlx_dtype) A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_wrapExternalSlab", @TypeOf(wrapExternalSlab), .{ slab, offset, dims, dtype });
    const t = core.wrapExternalSlabTensor(slab, offset, dtype, dims) catch |e| {
        _ = fail("wrap_external_slab", e);
        return .{};
    };
    return core.handle(t);
}
pub const arenaTotal = core.arenaTotal;
pub const wideArenaTotal = core.wideArenaTotal;
pub const narrowArenaTotal = core.narrowArenaTotal;
pub const hasOpenPass = core.hasOpenPass;
pub const isSuspended = core.isSuspended;
pub const canSuspendExecution = core.canSuspendExecution;
pub const SavedExecution = core.SavedExecution;
pub const suspendExecution = core.suspendExecution;
pub const resumeExecution = core.resumeExecution;
pub const touch = core.touch;
pub const touchSync = core.touchSync;

/// Custom-kernel launches that built their instance key since the process began.
pub fn kernelKeyBuilds() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_kernelKeyBuilds", @TypeOf(kernelKeyBuilds), .{});
    return kernel.key_builds;
}
/// Installs the engine's budget (`core.budget`) and records it as the cap of the model whose turn it is, which a
/// turn to that model installs again (`turnToModel`).
pub fn budget(bytes: u64) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_budget", @TypeOf(budget), .{bytes});
    return installFor(.{ .cap = bytes });
}

/// `budget` of a forward wider than a verify block of the model of `slot`, whatever turn it runs in: the cap stays
/// that model's until its next narrow forward lifts it (`liftWide`), whatever turns run between.
pub fn budgetWide(slot: *BudgetSlot, bytes: u64) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_budgetWide", @TypeOf(budgetWide), .{ slot, bytes });
    slot.cap = bytes;
    slot.wide = true;
    budget_slot = slot;
    return core.budget(bytes);
}

/// A narrow forward of the model of `slot` after its wide one, in whatever turn it runs: where the cap in force is
/// that model's or none, the free buffers past `bytes` go and no cap stays; the slot keeps no wide cap, so no later
/// turn of the model installs it again. The slot is cleared only once the trim has run.
pub fn liftWide(slot: *BudgetSlot, bytes: u64) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_liftWide", @TypeOf(liftWide), .{ slot, bytes });
    if (!slot.wide) return;
    if (budget_slot == slot or budget_slot == null) {
        try core.budget(bytes);
        slot.cap = null;
        slot.wide = false;
        if (budget_slot == slot) budget_slot = null;
        return core.budget(std.math.maxInt(u64));
    }
    slot.cap = null;
    slot.wide = false;
}

fn installFor(cap: BudgetSlot) core.Error!void {
    const owner = turn_slot orelse &no_model;
    const bytes = cap.cap.?;
    // The model's gate is its load's, whatever cap a forward records.
    owner.cap = cap.cap;
    owner.wide = cap.wide;
    budget_slot = owner;
    return core.budget(bytes);
}

/// `core.room`, recorded as part of the cap of the model whose turn it is when that cap is in force, which a turn
/// back to that model installs again. A turn of no model records it in no slot.
pub fn room(lens: []const usize) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_room", @TypeOf(room), .{lens});
    const before = core.poolLimit() orelse return;
    core.room(lens);
    const owner = turn_slot orelse return;
    if (owner != budget_slot) return;
    if (owner.cap) |bytes| owner.cap = bytes +| (core.poolLimit().? - before);
}
/// `room` for one tensor of `dims` and `dtype` about to be made: a request's cache buffer a forward grows, which
/// admission bills as the request's commit, not the forward's cap as its scratch.
pub fn roomFor(dims: []const c_int, dtype: mlx.mlx_dtype) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_roomFor", @TypeOf(roomFor), .{ dims, dtype });
    var bytes: usize = core.itemSize(dtype);
    for (dims) |d| bytes *= @intCast(d);
    room(&.{bytes});
}
pub const uncapped = core.uncapped;
pub const capped = core.capped;
pub const close = core.close;
pub const kernelProfile = core.kernelProfile;
pub const resetKernelProfile = core.resetKernelProfile;
pub const logKernelProfile = core.logKernelProfile;

pub const PassPhase = timeline.PassPhase;

/// Names what the host builds from here (0 other, 1 a forward, 2 a draft, 3 a verify, 4 a round's end): the debug
/// line charges each GPU pause to the phase whose pass ended it.
pub fn phase(now: u8) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_phase", @TypeOf(phase), .{now});
    core.phase = now;
}

/// Sets rich per-pass phase + batch shape metadata for `SUSHI_TIMELINE_TRACE`, returning the previous value.
pub fn setPassPhase(now: PassPhase) PassPhase {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_setPassPhase", @TypeOf(setPassPhase), .{now});
    const prev = core.pass_phase;
    core.pass_phase = now;
    return prev;
}

/// Maximum in-pass dispatch repeat factor (`SUSHI_REP_STAGE` / `SUSHI_REP_N`).
pub const max_repeat_n: u32 = core.max_repeat_n;

/// Sets the active zero-barrier dispatch repeat count for `SUSHI_REP_STAGE`, returning the previous count.
/// Values `<= 1` disable repetition.
pub fn setRepStage(n: u32) u32 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_setRepStage", @TypeOf(setRepStage), .{n});
    return core.setRepStage(n);
}
pub const trim = core.trim;
pub const makeCopiesAhead = ops.makeCopiesAhead;

pub const nowNs = core.nowNs;

/// A model's load has run every forward a request can (true), or a load begins (false).
pub fn seal(on: bool) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_seal", @TypeOf(seal), .{on});
    core.sealed = on;
    // A request's GPU time starts after the load's own forwards.
    if (on) _ = core.gpuTimeTaken();
}

pub const gpuTimeTaken = core.gpuTimeTaken;

/// Pipelines may be made from here to `Seal.end`, which seals again if it found the engine sealed: a warm inside a
/// load, or a tower's own.
pub fn unsealed() Seal {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_unsealed", @TypeOf(unsealed), .{});
    const was = core.sealed;
    core.sealed = false;
    return .{ .was = was };
}

pub const Seal = struct {
    was: bool,

    pub fn end(self: Seal) void {
        if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_Seal_end", @TypeOf(end), .{self});
        core.sealed = self.was;
    }
};

pub fn sealed() bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_sealed", @TypeOf(sealed), .{});
    return core.sealed;
}

pub const matrixUnits = @import("matmul.zig").matrixUnits;
pub const tf32Units = @import("matmul.zig").tf32Units;

pub const pipeline_cache = @import("pipeline_cache.zig");
pub const stock_kernels = stock;
pub const pipeline_registry = @import("pipeline_registry.zig");
pub const metallibPath = stock.metallibPath;

/// Pipelines launches took from those a manifest made ahead.
pub fn preloadedPipelines() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_preloadedPipelines", @TypeOf(preloadedPipelines), .{});
    return core.pipelines_preloaded;
}

/// Pipelines made while sealed: each was a stall inside a request.
pub fn latePipelines() u64 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_latePipelines", @TypeOf(latePipelines), .{});
    return core.pipelines_late;
}

pub const late_names = core.late_names;
/// A test that compiles after the seal on purpose says why; any other late pipeline fails its test (`leftByTest`).
pub const allowLatePipelines = core.allowLate;

/// A test's load sealed without its warm: its requests make their pipelines, and none of them is a warm's miss,
/// until it unloads (`warmSkippedEnd`).
pub fn warmSkipped() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_warmSkipped", @TypeOf(warmSkipped), .{});
    core.warmSkipped();
}

pub fn warmSkippedEnd() void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_warmSkippedEnd", @TypeOf(warmSkippedEnd), .{});
    core.warmSkippedEnd();
}

pub fn warmSkippedLoads() usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_warmSkippedLoads", @TypeOf(warmSkippedLoads), .{});
    return core.warmSkippedLoads();
}

/// Names the step the inference thread is in for the late-compile line; returns the step it replaces.
pub fn lateWhere(text: []const u8) []const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_lateWhere", @TypeOf(lateWhere), .{text});
    defer core.late_where = text;
    return core.late_where;
}

/// Pipelines the engine has made in this process and the time they took.
pub fn pipelinesMade() struct { count: u64, ns: u64 } {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_pipelinesMade", @TypeOf(pipelinesMade), .{});
    return .{ .count = core.pipelines, .ns = core.pipeline_ns };
}
pub const isStream = core.isStream;
pub const exactF32 = @import("matmul.zig").exactF32;

/// The bytes from an array of the engine's buffer start to its element 0; null for an array of MLX's.
pub fn byteOffset(a: A) ?usize {
    if (!core.isOurs(a)) return null;
    const t = core.of(a);
    return t.store.at + t.offset;
}

// ── Vectors ──

/// A vector of array handles, ours or MLX's, each a reference the vector owns.
const Vec = struct { items: std.ArrayList(A) = .empty };

pub fn isVec(v: V) bool {
    return @intFromPtr(v.ctx) & 1 != 0;
}

fn vecOf(v: V) *Vec {
    return @ptrFromInt(@intFromPtr(v.ctx) & ~@as(usize, 1));
}

fn newVec() ?*Vec {
    const v = gpa.create(Vec) catch return null;
    v.* = .{};
    return v;
}

fn vecHandle(v: *Vec) V {
    return .{ .ctx = @ptrFromInt(@intFromPtr(v) | 1) };
}

fn putVec(comptime what: []const u8, res: *V, tensors: []const *Tensor) c_int {
    const v = newVec() orelse {
        for (tensors) |t| core.release(t);
        return fail(what, error.OutOfMemory);
    };
    v.items.ensureTotalCapacity(gpa, tensors.len) catch {
        gpa.destroy(v);
        for (tensors) |t| core.release(t);
        return fail(what, error.OutOfMemory);
    };
    for (tensors) |t| v.items.appendAssumeCapacity(core.handle(t));
    if (res.ctx != null) _ = if (isVec(res.*)) mlx_vector_array_free(res.*) else 0;
    res.* = vecHandle(v);
    return 0;
}

fn vecAppend(v: *Vec, a: A) bool {
    var held: A = .{};
    if (mlx_array_set(&held, a) != 0) return false;
    v.items.append(gpa, held) catch {
        _ = mlx_array_free(held);
        return false;
    };
    return true;
}

pub fn mlx_vector_array_new() V {
    return vecHandle(newVec() orelse return .{});
}

pub fn mlx_vector_array_new_data(items: [*]const A, n: usize) V {
    const v = newVec() orelse return .{};
    for (items[0..n]) |a| {
        if (!vecAppend(v, a)) {
            _ = mlx_vector_array_free(vecHandle(v));
            return .{};
        }
    }
    return vecHandle(v);
}

pub fn mlx_vector_array_new_value(a: A) V {
    return mlx_vector_array_new_data(@ptrCast(&a), 1);
}

pub fn mlx_vector_array_free(v: V) c_int {
    const vec = vecOf(v);
    for (vec.items.items) |a| _ = mlx_array_free(a);
    vec.items.deinit(gpa);
    gpa.destroy(vec);
    return 0;
}

pub fn mlx_vector_array_size(v: V) usize {
    return vecOf(v).items.items.len;
}

pub fn mlx_vector_array_get(res: *A, v: V, idx: usize) c_int {
    const items = vecOf(v).items.items;
    if (idx >= items.len) return fail("vector_array_get", error.TensorShape);
    return mlx_array_set(res, items[idx]);
}

pub fn mlx_vector_array_append_value(v: V, a: A) c_int {
    return if (vecAppend(vecOf(v), a)) 0 else fail("vector_array_append", error.OutOfMemory);
}

/// The arrays of a vector as tensors: the caller gives them to `releaseAll`.
fn takeAll(v: V) core.Error![]*Tensor {
    if (!isVec(v)) return core.refusing("non-Cooler vector in zero-MLX build", error.TensorUnsupported);
    const count = vecOf(v).items.items.len;
    const out = try gpa.alloc(*Tensor, count);
    errdefer gpa.free(out);
    var n: usize = 0;
    errdefer for (out[0..n]) |t| core.release(t);
    for (vecOf(v).items.items) |a| {
        out[n] = try core.take(a);
        n += 1;
    }
    return out;
}

fn releaseAll(parts: []*Tensor) void {
    for (parts) |t| core.release(t);
    gpa.free(parts);
}

// ── Evaluation ──

pub fn mlx_eval(v: V) c_int {
    if (isVec(v)) {
        for (vecOf(v).items.items) |a| {
            if (core.isOurs(a)) {
                _ = core.ready(a) catch |e| return fail("eval", e);
            } else return fail("eval", core.refusing("non-Cooler handle in zero-MLX build", error.TensorUnsupported));
        }
    }
    core.sync() catch |e| return fail("eval", e);
    core.evalPoint() catch |e| return fail("eval", e);
    return 0;
}

/// Hands what is encoded to the GPU.
pub fn mlx_async_eval(v: V) c_int {
    if (isVec(v)) {
        for (vecOf(v).items.items) |a| {
            if (core.isOurs(a)) {
                _ = core.ready(a) catch |e| return fail("async_eval", e);
            } else return fail("async_eval", core.refusing("non-Cooler handle in zero-MLX build", error.TensorUnsupported));
        }
    }
    core.submit() catch |e| return fail("async_eval", e);
    return 0;
}

/// Hands the open pass to the GPU without waiting, for a host about to block on something that is not the GPU.
pub fn submit() core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_submit", @TypeOf(submit), .{});
    if (enabled) try core.submit();
}

/// Waits for every submitted and open engine pass to finish on the GPU.
pub fn sync() core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_sync", @TypeOf(sync), .{});
    if (enabled) try core.sync();
}

/// Hands the open pass to the GPU signaling `gpu_done_ev` for RDMA overlap without draining the host thread.
pub fn submitForRdma(src: *const core.Tensor, dst: *core.Tensor, rdma_seq: u64) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_submitForRdma", @TypeOf(submitForRdma), .{ src, dst, rdma_seq });
    if (enabled) try core.submitForRdma(src, dst, rdma_seq);
}

/// Records RDMA watermarks after a host-synchronized `hostRead` of `src` (wide/unaligned fallback).
pub fn recordHostSyncedRdma(src: *const core.Tensor, dst: *core.Tensor, rdma_seq: u64) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_recordHostSyncedRdma", @TypeOf(recordHostSyncedRdma), .{ src, dst, rdma_seq });
    if (enabled) core.recordHostSyncedRdma(src, dst, rdma_seq);
}

/// Waits only until the submitted pass that last wrote `a` completes, leaving later submitted passes running.
pub fn waitWritten(a: A) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_waitWritten", @TypeOf(waitWritten), .{a});
    if (!enabled) return;
    const t = try core.ready(a);
    try core.waitWritten(t);
}

/// Dispatches encoded and not yet handed over.
pub fn openDispatches() u32 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_openDispatches", @TypeOf(openDispatches), .{});
    return if (enabled) core.openDispatches() else 0;
}

pub fn mlx_synchronize(s: S) c_int {
    _ = s;
    core.sync() catch |e| return fail("synchronize", e);
    return 0;
}

pub fn mlx_stream_free(s: S) c_int {
    _ = s;
    return 0;
}

// ── Views ──

pub fn mlx_reshape(res: *A, a: A, dims: [*]const c_int, n: usize, _: S) c_int {
    return op1("reshape", res, a, ops.reshape, .{dims[0..n]});
}

pub fn mlx_transpose_axes(res: *A, a: A, axes: [*]const c_int, n: usize, _: S) c_int {
    return op1("transpose", res, a, ops.transpose, .{axes[0..n]});
}

pub fn mlx_transpose(res: *A, a: A, _: S) c_int {
    const x = core.take(a) catch |e| return fail("transpose", e);
    defer core.release(x);
    var axes: [core.max_dims]c_int = undefined;
    for (0..x.ndim) |i| axes[i] = @intCast(x.ndim - 1 - i);
    return put(res, ops.transpose(x, axes[0..x.ndim]) catch |e| return fail("transpose", e));
}

pub fn mlx_slice(res: *A, a: A, start: [*]const c_int, n_start: usize, stop: [*]const c_int, n_stop: usize, step: [*]const c_int, n_step: usize, _: S) c_int {
    return op1("slice", res, a, ops.slice, .{ start[0..n_start], stop[0..n_stop], step[0..n_step] });
}

pub fn mlx_squeeze(res: *A, a: A, _: S) c_int {
    return op1("squeeze", res, a, ops.squeeze, .{@as(?[]const c_int, null)});
}

pub fn mlx_expand_dims(res: *A, a: A, axis: c_int, _: S) c_int {
    return op1("expand_dims", res, a, ops.expandDims, .{axis});
}

pub fn mlx_broadcast_to(res: *A, a: A, dims: [*]const c_int, n: usize, _: S) c_int {
    return op1("broadcast_to", res, a, ops.broadcastTo, .{dims[0..n]});
}

pub fn mlx_astype(res: *A, a: A, dtype: mlx.mlx_dtype, _: S) c_int {
    return op1("astype", res, a, ops.astype, .{dtype});
}

pub fn mlx_view(res: *A, a: A, dtype: mlx.mlx_dtype, _: S) c_int {
    return op1("view", res, a, ops.reinterpret, .{dtype});
}

/// MLX's `copy` primitive shares its input's buffer (`Copy::eval_gpu` is `copy_shared_buffer`): a share, not a pass.
pub fn mlx_copy(res: *A, a: A, _: S) c_int {
    return op1("copy", res, a, core.share, .{});
}

/// A copy of `a` in a buffer of its own, where `mlx_copy` gives a share of `a`'s.
pub fn copyOwned(res: *A, a: A) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_copyOwned", @TypeOf(copyOwned), .{ res, a });
    return op1("copy_owned", res, a, ops.contiguousCopy, .{});
}

pub fn mlx_contiguous(res: *A, a: A, _: bool, _: S) c_int {
    return op1("contiguous", res, a, ops.contiguous, .{});
}

// ── Elementwise, reductions, indexing ──

fn bin(comptime op: ops.Binary) fn (*A, A, A, S) c_int {
    return struct {
        fn f(res: *A, a: A, b: A, _: S) c_int {
            const x = core.take(a) catch |e| return fail(@tagName(op), e);
            defer core.release(x);
            const y = core.take(b) catch |e| return fail(@tagName(op), e);
            defer core.release(y);
            return put(res, binaryOf(op, x, y) catch |e| return fail(@tagName(op), e));
        }
    }.f;
}

/// The dtype MLX's op gives two operands: a division and logaddexp at least a float, a logical op bool, any other
/// the promoted type (`ops.promoteTypes`). Both operands are cast to it first, as MLX casts them.
fn binaryOf(comptime op: ops.Binary, x: *Tensor, y: *Tensor) core.Error!*Tensor {
    const promoted = ops.promoteTypes(x.dtype, y.dtype);
    const to: core.Dtype = switch (op) {
        .divide, .logaddexp => switch (promoted) {
            .float16, .bfloat16, .float32, .float64 => promoted,
            else => .float32,
        },
        .logical_and, .logical_or => .bool_,
        else => promoted,
    };
    if (x.dtype == to and y.dtype == to) return if (op == .floor_divide) floorDivideOf(x, y) else ops.binary(op, x, y);
    const cx = try ops.astype(x, to);
    defer core.release(cx);
    const cy = try ops.astype(y, to);
    defer core.release(cy);
    return binaryOf(op, cx, cy);
}

fn un(comptime op: ops.Unary) fn (*A, A, S) c_int {
    return struct {
        fn f(res: *A, a: A, _: S) c_int {
            const x = core.take(a) catch |e| return fail(@tagName(op), e);
            defer core.release(x);
            return put(res, unaryAsMlx(op, x) catch |e| return fail(@tagName(op), e));
        }
    }.f;
}

/// `op` under MLX's dtype rule: the float ops take `at_least_float` of their input, abs and floor keep an integer's or
/// a bool's dtype through MLX's own kernels for it, and negative refuses a bool as MLX does.
fn unaryAsMlx(comptime op: ops.Unary, x: *Tensor) core.Error!*Tensor {
    switch (op) {
        .exp, .log, .sigmoid, .sqrt, .rsqrt, .erf, .tanh, .cos, .sin, .log1p => return onFloat(struct {
            fn g(t: *Tensor) core.Error!*Tensor {
                return ops.unary(op, t);
            }
        }.g)(x),
        .negative => if (x.dtype == .bool_) return core.refusing("negative of a bool, which MLX refuses", error.TensorDtype),
        .abs, .floor, .square, .sign, .round => {},
    }
    return ops.unary(op, x);
}

/// `f` over `at_least_float` of its input, as MLX's float ops cast theirs.
fn onFloat(comptime f: fn (*Tensor) core.Error!*Tensor) fn (*Tensor) core.Error!*Tensor {
    return struct {
        fn g(x: *Tensor) core.Error!*Tensor {
            const t = try dtype_rule.as(x, dtype_rule.atLeastFloat(x.dtype));
            defer core.release(t);
            return f(t);
        }
    }.g;
}

/// An elementwise chain the engine runs as one kernel (`tensor/chains.zig`): null off the engine's stream, and for inputs
/// that are not bf16 or f16 of one dtype (an f32 chain may contract into an fma), where the caller runs the ops.
pub const chains = @import("chains.zig");

fn runFusedChain(comptime c: chains.Chain, s: S, inputs: []const A) error{TensorError}!?A {
    if (!core.isStream(s)) return null;
    var ts: [3]*Tensor = undefined;
    var n: usize = 0;
    defer for (ts[0..n]) |t| core.release(t);
    for (inputs) |a| {
        ts[n] = core.take(a) catch |e| {
            _ = fail(c.tag, e);
            return error.TensorError;
        };
        n += 1;
    }
    const dt = ts[0].dtype;
    if (dt != .bfloat16 and dt != .float16) return null;
    for (ts[1..n]) |t| if (t.dtype != dt) return null;
    const out = ops.chain(c.tag, c.expr, ts[0..n]) catch |e| {
        _ = fail(c.tag, e);
        return error.TensorError;
    };
    var res: A = .{ .ctx = null };
    _ = put(&res, out);
    return res;
}

pub fn fusedChainByTag(tag: []const u8, s: S, inputs: []const A) error{TensorError}!?A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_fusedChainByTag", @TypeOf(fusedChainByTag), .{ tag, s, inputs });
    inline for (.{
        chains.sigmoid_gated_add,
        chains.twice_sigmoid,
        chains.multiply_add,
        chains.sigmoid_gate,
        chains.ple_gate,
        chains.silu,
    }) |c| {
        if (std.mem.eql(u8, tag, c.tag)) return runFusedChain(c, s, inputs);
    }
    unreachable;
}

pub fn fusedChain(comptime c: chains.Chain, s: S, inputs: []const A) error{TensorError}!?A {
    if (comptime split.call_cooler_extern) return fusedChainByTag(c.tag, s, inputs);
    return runFusedChain(c, s, inputs);
}

pub const mlx_add = bin(.add);
pub const mlx_subtract = bin(.subtract);
pub const mlx_multiply = bin(.multiply);
pub const mlx_divide = bin(.divide);
pub const mlx_maximum = bin(.maximum);
pub const mlx_minimum = bin(.minimum);
pub const mlx_less = bin(.less);
pub const mlx_less_equal = bin(.less_equal);
pub const mlx_greater = bin(.greater);
pub const mlx_greater_equal = bin(.greater_equal);
pub const mlx_equal = bin(.equal);
pub const mlx_logical_and = bin(.logical_and);
pub const mlx_logical_or = bin(.logical_or);

pub const mlx_logaddexp = bin(.logaddexp);
pub const mlx_remainder = bin(.remainder);

/// MLX's take without an axis: a take along the first axis of the array read flat.
pub fn mlx_take(res: *A, a: A, indices: A, _: S) c_int {
    const x = core.take(a) catch |e| return fail("take", e);
    defer core.release(x);
    const flat = ops.reshape(x, &.{@intCast(x.size())}) catch |e| return fail("take", e);
    defer core.release(flat);
    const i = core.take(indices) catch |e| return fail("take", e);
    defer core.release(i);
    return put(res, ops.take(flat, i, 0) catch |e| return fail("take", e));
}
pub const mlx_exp = un(.exp);
pub const mlx_log = un(.log);
pub const mlx_abs = un(.abs);
pub const mlx_sigmoid = un(.sigmoid);
pub const mlx_sqrt = un(.sqrt);
pub const mlx_rsqrt = un(.rsqrt);
pub const mlx_square = un(.square);
pub const mlx_floor = un(.floor);
pub const mlx_negative = un(.negative);

/// MLX's integer floor divide of unsigned operands is their quotient (the remainder step cannot fire); of floats it is
/// the floor of the quotient.
pub const mlx_floor_divide = bin(.floor_divide);

fn floorDivideOf(x: *Tensor, y: *Tensor) core.Error!*Tensor {
    switch (x.dtype) {
        .uint8, .uint16, .uint32, .uint64 => return ops.binary(.divide, x, y),
        .int8, .int16, .int32, .int64 => return ops.binary(.floor_divide, x, y),
        .float32, .float16, .bfloat16 => {
            const q = try ops.binary(.divide, x, y);
            defer core.release(q);
            return ops.unary(.floor, q);
        },
        else => return core.refusing("floor_divide of a dtype other than an integer or a float", error.TensorDtype),
    }
}

pub fn mlx_where(res: *A, cond: A, a: A, b: A, _: S) c_int {
    const c = core.take(cond) catch |e| return fail("where", e);
    defer core.release(c);
    return op2("where", res, a, b, whereOf, .{c});
}

fn whereOf(x: *Tensor, y: *Tensor, c: *Tensor) core.Error!*Tensor {
    return ops.where(c, x, y);
}

pub fn mlx_round(res: *A, a: A, decimals: c_int, _: S) c_int {
    return op1("round", res, a, roundOf, .{decimals});
}

fn roundIntNeg(x: *Tensor, abs_dec: u32) core.Error!*Tensor {
    if (x.dtype == .bool_ or abs_dec >= 20) return ops.zeros(x.dims(), x.dtype);
    var d: u64 = 1;
    for (0..abs_dec) |_| d *= 10;
    const half: u64 = d / 2;
    const zero_v: u64 = 0;
    const one_v: u64 = 1;
    const two_v: u64 = 2;
    const d_t = try core.fromHost(std.mem.asBytes(&d), .uint64, &.{});
    defer core.release(d_t);
    const half_t = try core.fromHost(std.mem.asBytes(&half), .uint64, &.{});
    defer core.release(half_t);
    const zero_u = try core.fromHost(std.mem.asBytes(&zero_v), .uint64, &.{});
    defer core.release(zero_u);
    const one_u = try core.fromHost(std.mem.asBytes(&one_v), .uint64, &.{});
    defer core.release(one_u);
    const two_u = try core.fromHost(std.mem.asBytes(&two_v), .uint64, &.{});
    defer core.release(two_u);

    const is_signed = x.dtype == .int8 or x.dtype == .int16 or x.dtype == .int32 or x.dtype == .int64;
    var neg_opt: ?*Tensor = null;
    defer if (neg_opt) |n| core.release(n);
    const mag = if (is_signed) blk: {
        const xi = if (x.dtype == .int64) try core.share(x) else try ops.astype(x, .int64);
        defer core.release(xi);
        const zero_i_v: i64 = 0;
        const zero_i = try core.fromHost(std.mem.asBytes(&zero_i_v), .int64, &.{});
        defer core.release(zero_i);
        const neg = try ops.binary(.less, xi, zero_i);
        neg_opt = neg;
        const xu = try ops.astype(xi, .uint64);
        defer core.release(xu);
        const neg_xu = try ops.binary(.subtract, zero_u, xu);
        defer core.release(neg_xu);
        break :blk try ops.where(neg, neg_xu, xu);
    } else if (x.dtype == .uint64)
        try core.share(x)
    else
        try ops.astype(x, .uint64);
    defer core.release(mag);

    const q = try ops.binary(.divide, mag, d_t);
    defer core.release(q);
    const r = try ops.binary(.remainder, mag, d_t);
    defer core.release(r);
    const q_mod2 = try ops.binary(.remainder, q, two_u);
    defer core.release(q_mod2);
    const q_odd = try ops.binary(.equal, q_mod2, one_u);
    defer core.release(q_odd);
    const gt = try ops.binary(.greater, r, half_t);
    defer core.release(gt);
    const eq = try ops.binary(.equal, r, half_t);
    defer core.release(eq);
    const tie_up = try ops.binary(.logical_and, eq, q_odd);
    defer core.release(tie_up);
    const up = try ops.binary(.logical_or, gt, tie_up);
    defer core.release(up);
    const q_plus = try ops.binary(.add, q, one_u);
    defer core.release(q_plus);
    const q_rounded = try ops.where(up, q_plus, q);
    defer core.release(q_rounded);
    const mag_rounded = try ops.binary(.multiply, q_rounded, d_t);
    defer core.release(mag_rounded);

    if (is_signed) {
        const neg_res = try ops.binary(.subtract, zero_u, mag_rounded);
        defer core.release(neg_res);
        const res_u = try ops.where(neg_opt.?, neg_res, mag_rounded);
        defer core.release(res_u);
        const res_i = try ops.astype(res_u, .int64);
        if (x.dtype == .int64) return res_i;
        defer core.release(res_i);
        return ops.astype(res_i, x.dtype);
    }
    if (x.dtype == .uint64) return core.share(mag_rounded);
    return ops.astype(mag_rounded, x.dtype);
}

fn roundOf(x: *Tensor, decimals: c_int) core.Error!*Tensor {
    const is_float = x.dtype == .float32 or x.dtype == .float16 or x.dtype == .bfloat16;
    if (!is_float) {
        if (decimals >= 0) return core.share(x);
        return roundIntNeg(x, @abs(decimals));
    }
    if (decimals == 0) return ops.unary(.round, x);
    if (decimals >= 39) return core.share(x);
    if (decimals <= -39) {
        const zero_v: f32 = 0.0;
        const inf_v: f32 = std.math.inf(f32);
        const zf = try core.fromHost(std.mem.asBytes(&zero_v), .float32, &.{});
        defer core.release(zf);
        const z = try dtype_rule.as(zf, x.dtype);
        defer core.release(z);
        const inf_f = try core.fromHost(std.mem.asBytes(&inf_v), .float32, &.{});
        defer core.release(inf_f);
        const inf_dt = try dtype_rule.as(inf_f, x.dtype);
        defer core.release(inf_dt);
        const ax = try ops.unary(.abs, x);
        defer core.release(ax);
        const is_inf = try ops.binary(.equal, ax, inf_dt);
        defer core.release(is_inf);
        const sz = try ops.binary(.multiply, x, z);
        defer core.release(sz);
        return ops.where(is_inf, x, sz);
    }
    const scale_val: f32 = @floatCast(std.math.pow(f64, 10.0, @floatFromInt(@abs(decimals))));
    const sc = try core.fromHost(std.mem.asBytes(&scale_val), .float32, &.{});
    defer core.release(sc);
    const xf = if (x.dtype == .float32) try core.share(x) else try ops.astype(x, .float32);
    defer core.release(xf);
    const scaled = if (decimals > 0)
        try ops.binary(.multiply, xf, sc)
    else
        try ops.binary(.divide, xf, sc);
    defer core.release(scaled);
    const r = try ops.unary(.round, scaled);
    defer core.release(r);
    const unscaled = if (decimals > 0)
        try ops.binary(.divide, r, sc)
    else
        try ops.binary(.multiply, r, sc);
    if (x.dtype == .float32) return unscaled;
    defer core.release(unscaled);
    return ops.astype(unscaled, x.dtype);
}

pub fn mlx_sum(res: *A, a: A, keepdims: bool, _: S) c_int {
    return op1("sum", res, a, sumAllOf, .{keepdims});
}

fn sumAllOf(x: *Tensor, keepdims: bool) core.Error!*Tensor {
    const t = try dtype_rule.as(x, dtype_rule.sumOf(x.dtype));
    defer core.release(t);
    return ops.sumAll(t, keepdims);
}

pub fn mlx_topk_axis(res: *A, a: A, k: c_int, axis: c_int, _: S) c_int {
    return op1("topk", res, a, topkOf, .{ k, axis });
}

fn topkOf(x: *Tensor, k: c_int, axis: c_int) core.Error!*Tensor {
    const at = try core.resolveAxis(axis, x.ndim);
    const dim = x.shape[at];
    if (k < 0 or k > dim) return error.TensorShape;
    if (k == 0) {
        var out_shape: [core.max_dims]c_int = x.shape;
        out_shape[at] = 0;
        return core.fresh(x.dtype, out_shape[0..x.ndim]);
    }
    const sorted = try sorting.sort(x, @intCast(at), false);
    defer core.release(sorted);
    var start: [core.max_dims]c_int = @splat(0);
    var stop: [core.max_dims]c_int = x.shape;
    var step: [core.max_dims]c_int = @splat(1);
    start[at] = dim - k;
    stop[at] = dim;
    const tail = try ops.slice(sorted, start[0..x.ndim], stop[0..x.ndim], step[0..x.ndim]);
    defer core.release(tail);
    return ops.contiguousCopy(tail);
}

pub fn mlx_sum_axis(res: *A, a: A, axis: c_int, keepdims: bool, _: S) c_int {
    return op1("sum", res, a, sumOf, .{ axis, keepdims });
}

fn sumOf(x: *Tensor, axis: c_int, keepdims: bool) core.Error!*Tensor {
    const t = try dtype_rule.as(x, dtype_rule.sumOf(x.dtype));
    defer core.release(t);
    return ops.reduce(.sum, t, axis, keepdims);
}

pub fn mlx_max_axis(res: *A, a: A, axis: c_int, keepdims: bool, _: S) c_int {
    return op1("max", res, a, maxOf, .{ axis, keepdims });
}

fn maxOf(x: *Tensor, axis: c_int, keepdims: bool) core.Error!*Tensor {
    return ops.reduce(.max, x, axis, keepdims);
}

pub fn mlx_max(res: *A, a: A, keepdims: bool, _: S) c_int {
    return op1("max", res, a, ops.maxAll, .{keepdims});
}

pub fn mlx_any_axes(res: *A, a: A, axes: [*]const c_int, n: usize, keepdims: bool, _: S) c_int {
    return op1("any", res, a, ops.anyAxes, .{ axes[0..n], keepdims });
}

/// MLX's Metal `ArgPartition` is its argsort (`gpu_merge_sort`); `kth` is checked as MLX checks it.
pub fn mlx_argpartition_axis(res: *A, a: A, kth: c_int, axis: c_int, _: S) c_int {
    const x = core.take(a) catch |e| return fail("argpartition", e);
    defer core.release(x);
    const at = if (axis < 0) axis + @as(c_int, x.ndim) else axis;
    if (at < 0 or at >= x.ndim) return fail("argpartition", error.TensorShape);
    const k = if (kth < 0) kth + x.shape[@intCast(at)] else kth;
    if (k < 0 or k >= x.shape[@intCast(at)]) return fail("argpartition", error.TensorShape);
    return put(res, sorting.sort(x, at, true) catch |e| return fail("argpartition", e));
}

pub fn mlx_all(res: *A, a: A, keepdims: bool, _: S) c_int {
    return op1("all", res, a, ops.allOf, .{keepdims});
}

pub fn mlx_isfinite(res: *A, a: A, _: S) c_int {
    return op1("isfinite", res, a, ops.isFinite, .{});
}

pub fn mlx_array_equal(res: *A, a: A, b: A, equal_nan: bool, _: S) c_int {
    return op2("array_equal", res, a, b, ops.arrayEqual, .{equal_nan});
}

pub fn mlx_logsumexp_axis(res: *A, a: A, axis: c_int, keepdims: bool, _: S) c_int {
    const x = core.take(a) catch |e| return fail("logsumexp", e);
    defer core.release(x);
    if (axis != -1 and axis != @as(c_int, x.ndim) - 1) return fail("logsumexp", core.refusing("an axis but the last is not ported", error.TensorUnsupported));
    return put(res, stock.logsumexpLast(x, keepdims) catch |e| return fail("logsumexp", e));
}

pub fn mlx_conv1d(res: *A, input: A, weight: A, stride: c_int, padding: c_int, dilation: c_int, groups: c_int, _: S) c_int {
    const x = core.take(input) catch |e| return fail("conv1d", e);
    defer core.release(x);
    const w = core.take(weight) catch |e| return fail("conv1d", e);
    defer core.release(w);
    const depthwise = x.ndim == 3 and w.ndim == 3 and groups == x.shape[2] and groups == w.shape[0] and w.shape[2] == 1;
    if (!depthwise or stride != 1 or padding != 0 or dilation < 1)
        return fail("conv1d", core.refusing("a conv1d that is not depthwise at stride 1 with no padding is not ported", error.TensorUnsupported));
    // Depthwise conv1d with dilation step `stride_t * dilation` in `depthwise_conv_1d`.
    if (dilation == 1) return put(res, stock.depthwiseConv1d(x, w) catch |e| return fail("conv1d", e));
    return put(res, stock.dilatedDepthwiseConv1d(x, w, @intCast(dilation)) catch |e| return fail("conv1d", e));
}

pub fn mlx_fast_rope(res: *A, x: A, dims: c_int, traditional: bool, base: mlx.mlx_optional_float, scale: f32, offset: c_int, freqs: A, s: S) c_int {
    const at = core.fromHost(std.mem.asBytes(&offset), .int32, &.{}) catch |e| return fail("rope", e);
    defer core.release(at);
    return ropeOf(res, x, dims, traditional, base, scale, core.handle(at), freqs, s);
}

pub fn mlx_fast_rope_dynamic(res: *A, x: A, dims: c_int, traditional: bool, base: mlx.mlx_optional_float, scale: f32, offset: A, freqs: A, s: S) c_int {
    return ropeOf(res, x, dims, traditional, base, scale, offset, freqs, s);
}

fn ropeOf(res: *A, x: A, dims: c_int, traditional: bool, base: mlx.mlx_optional_float, scale: f32, offset: A, freqs: A, _: S) c_int {
    if ((freqs.ctx != null) == base.has_value) return fail("rope", core.refusing("one of base and freqs, never both or neither", error.TensorUnsupported));
    if (dims <= 0) return fail("rope", error.TensorShape);
    const t = core.take(x) catch |e| return fail("rope", e);
    defer core.release(t);
    const o = core.take(offset) catch |e| return fail("rope", e);
    defer core.release(o);
    const f = if (freqs.ctx != null) core.take(freqs) catch |e| return fail("rope", e) else null;
    defer if (f) |v| core.release(v);
    return put(res, stock.rope(t, @intCast(dims), traditional, if (base.has_value) base.value else 1.0, scale, o, f) catch |e| return fail("rope", e));
}

pub fn mlx_tile(res: *A, a: A, reps: [*]const c_int, n: usize, _: S) c_int {
    return op1("tile", res, a, ops.tile, .{reps[0..n]});
}

pub fn mlx_split(res: *V, a: A, parts: c_int, axis: c_int, _: S) c_int {
    const x = core.take(a) catch |e| return fail("split", e);
    defer core.release(x);
    if (parts <= 0 or parts > 64) return fail("split", core.refusing("a split into more than 64 parts", error.TensorUnsupported));
    var pieces: [64]*Tensor = undefined;
    const got = pieces[0..@intCast(parts)];
    ops.split(x, parts, axis, got) catch |e| return fail("split", e);
    return putVec("split", res, got);
}

pub fn mlx_full(res: *A, dims: [*]const c_int, n: usize, val: A, dtype: mlx.mlx_dtype, _: S) c_int {
    const v = core.take(val) catch |e| return fail("full", e);
    defer core.release(v);
    return put(res, ops.full(dims[0..n], v, dtype) catch |e| return fail("full", e));
}

pub fn mlx_ones(res: *A, dims: [*]const c_int, n: usize, dtype: mlx.mlx_dtype, _: S) c_int {
    return put(res, ops.onesOf(dims[0..n], dtype) catch |e| return fail("ones", e));
}

pub fn mlx_argmax_axis(res: *A, a: A, axis: c_int, keepdims: bool, _: S) c_int {
    return op1("argmax", res, a, ops.argmax, .{ axis, keepdims });
}

pub fn mlx_mean_axis(res: *A, a: A, axis: c_int, keepdims: bool, _: S) c_int {
    return op1("mean", res, a, meanOf, .{ axis, keepdims });
}

/// MLX's mean: the sum times `1 / n`, the reciprocal taken in double and stored in the array's float dtype.
fn meanOf(x: *Tensor, axis: c_int, keepdims: bool) core.Error!*Tensor {
    switch (x.dtype) {
        .float32, .float16, .bfloat16 => {},
        else => return core.refusing("a mean over a dtype that is not float", error.TensorUnsupported),
    }
    const at = try core.resolveAxis(axis, x.ndim);
    const sum = try ops.reduce(.sum, x, axis, keepdims);
    defer core.release(sum);
    const scale = try core.scalar(1.0 / @as(f64, @floatFromInt(x.shape[at])), x.dtype);
    defer core.release(scale);
    return ops.binary(.multiply, sum, scale);
}

pub fn mlx_softmax_axis(res: *A, a: A, axis: c_int, precise: bool, _: S) c_int {
    return op1("softmax", res, a, softmaxOf, .{ axis, precise });
}

/// MLX's softmax: its fused kernel over the last axis, and `exp(x - max) / sum` over any other.
fn softmaxOf(x: *Tensor, axis: c_int, precise: bool) core.Error!*Tensor {
    if (x.size() == 0) return core.share(x);
    if (x.dtype != .float32 and x.dtype != .float16 and x.dtype != .bfloat16) return core.refusing("softmax of a dtype other than f32, f16 and bf16", error.TensorDtype);
    if (axis == -1 or axis == @as(c_int, x.ndim) - 1) return stock.softmaxLast(x, precise);
    const in = if (precise) try ops.astype(x, .float32) else try core.share(x);
    defer core.release(in);
    const top = try ops.reduce(.max, in, axis, true);
    defer core.release(top);
    const shifted = try ops.binary(.subtract, in, top);
    defer core.release(shifted);
    const ex = try ops.unary(.exp, shifted);
    defer core.release(ex);
    const total = try ops.reduce(.sum, ex, axis, true);
    defer core.release(total);
    const share = try ops.binary(.divide, ex, total);
    defer core.release(share);
    return ops.astype(share, x.dtype);
}

pub fn mlx_matmul(res: *A, a: A, b: A, _: S) c_int {
    return op2("matmul", res, a, b, matmulOf, .{});
}

fn matmulOf(a: *Tensor, b: *Tensor) core.Error!*Tensor {
    if (a.dtype == b.dtype) return @import("matmul.zig").matmul(a, b);
    const dt = dtype_rule.promoteFloats(a.dtype, b.dtype) orelse return @import("matmul.zig").matmul(a, b);
    const pa = try dtype_rule.as(a, dt);
    defer core.release(pa);
    const pb = try dtype_rule.as(b, dt);
    defer core.release(pb);
    return @import("matmul.zig").matmul(pa, pb);
}

/// `mlx_matmul` of two matrices on the engine, its kernel and tile chosen as for `rows_as` rows of `a`
/// (`matmul.matmulRowsAs`).
pub fn matmulRowsAs(res: *A, a: A, b: A, rows_as: usize) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_matmulRowsAs", @TypeOf(matmulRowsAs), .{ res, a, b, rows_as });
    return op2("matmul", res, a, b, @import("matmul.zig").matmulRowsAs, .{rows_as});
}

pub fn matmulGrouped(res: *A, a: A, b: A, transposed_b: bool) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_matmulGrouped", @TypeOf(matmulGrouped), .{ res, a, b, transposed_b });
    return op2("matmul", res, a, b, @import("matmul.zig").matmulGrouped, .{transposed_b});
}

/// A new engine buffer of `dims`, unwritten (no dispatch): the result a block's rows fill through `matmulInto`.
pub fn freshArray(res: *A, dims: []const c_int, dtype: mlx.mlx_dtype) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_freshArray", @TypeOf(freshArray), .{ res, dims, dtype });
    return put(res, core.fresh(dtype, dims) catch |e| return fail("fresh", e));
}

/// Writes `update` into engine-owned `dst.*` at `[start, stop)` (unit strides) in place and settles immediately so
/// pending group scratch does not accumulate across groups. Engine-only: refuses non-engine destinations.
pub fn writeSlice(dst: *A, update: A, start: []const c_int, stop: []const c_int) anyerror!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_writeSlice", @TypeOf(writeSlice), .{ dst, update, start, stop });
    if (!core.isOurs(dst.*)) return core.refusing("a slice write into a non-engine destination", error.TensorUnsupported);
    const up = blk: {
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(op2("slice_update", &next, dst.*, update, ops.sliceUpdate, .{ start, stop }));
        break :blk next;
    };
    _ = mlx.mlx_array_free(dst.*);
    dst.* = up;
    settleNow(dst.*) catch |e| {
        if (core.arenaActive()) dropPending(dst.*);
        return e;
    };
}

/// `matmul(a, b)` into `dst` (`matmul.matmulInto`).
pub fn matmulInto(a: A, b: A, dst: A) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_matmulInto", @TypeOf(matmulInto), .{ a, b, dst });
    const ta = core.take(a) catch |e| return fail("matmulInto", e);
    defer core.release(ta);
    const tb = core.take(b) catch |e| return fail("matmulInto", e);
    defer core.release(tb);
    const td = core.take(dst) catch |e| return fail("matmulInto", e);
    defer core.release(td);
    @import("matmul.zig").matmulInto(ta, tb, td) catch |e| return fail("matmulInto", e);
    return 0;
}

pub fn mlx_fast_layer_norm(res: *A, x: A, weight: A, bias: A, eps: f32, _: S) c_int {
    const tx = core.take(x) catch |e| return fail("layer_norm", e);
    defer core.release(tx);
    const tw: ?*Tensor = if (weight.ctx != null) core.take(weight) catch |e| return fail("layer_norm", e) else null;
    defer if (tw) |t| core.release(t);
    const tb: ?*Tensor = if (bias.ctx != null) core.take(bias) catch |e| return fail("layer_norm", e) else null;
    defer if (tb) |t| core.release(t);
    return put(res, layerNormOf(tx, tw, tb, eps) catch |e| return fail("layer_norm", e));
}

/// `fast::layer_norm`: x, the weight and the bias in their result type, which must be a float; a missing weight is a
/// 0-d one, a missing bias a 0-d zero. Caller-supplied weight/bias must be 1-d, matching `mlx::fast::layer_norm`.
fn layerNormOf(x: *Tensor, w: ?*Tensor, b: ?*Tensor, eps: f32) core.Error!*Tensor {
    if (w) |t| if (t.ndim != 1) return core.refusing("a layer norm weight that is not 1-d, which MLX refuses", error.TensorShape);
    if (b) |t| if (t.ndim != 1) return core.refusing("a layer norm bias that is not 1-d, which MLX refuses", error.TensorShape);
    var d = x.dtype;
    if (w) |t| d = ops.promoteTypes(d, t.dtype);
    // Matches `mlx::fast::layer_norm`: bias dtype promotes only when weight is supplied.
    if (w != null) if (b) |t| {
        d = ops.promoteTypes(d, t.dtype);
    };
    if (!dtype_rule.isFloat(d)) return core.refusing("a layer norm in a dtype that is not a float, which MLX refuses", error.TensorDtype);
    const px = try dtype_rule.as(x, d);
    defer core.release(px);
    const pw = try paramOr(w, 1, d);
    defer core.release(pw);
    const pb = try paramOr(b, 0, d);
    defer core.release(pb);
    return stock.layerNorm(px, pw, pb, eps);
}

/// `t` as `d`, or a 0-d `value` of `d` when there is none.
fn paramOr(t: ?*Tensor, value: f32, d: core.Dtype) core.Error!*Tensor {
    if (t) |given| return dtype_rule.as(given, d);
    const v = value;
    const one = try core.fromHost(std.mem.asBytes(&v), .float32, &.{});
    defer core.release(one);
    return dtype_rule.as(one, d);
}

pub fn mlx_fast_rms_norm(res: *A, x: A, weight: A, eps: f32, _: S) c_int {
    const tx = core.take(x) catch |e| return fail("rms_norm", e);
    defer core.release(tx);
    const tw: ?*Tensor = if (weight.ctx != null) core.take(weight) catch |e| return fail("rms_norm", e) else null;
    defer if (tw) |t| core.release(t);
    return put(res, rmsNormOf(tx, tw, eps) catch |e| return fail("rms_norm", e));
}

fn rmsNormOf(x: *Tensor, w: ?*Tensor, eps: f32) core.Error!*Tensor {
    if (w) |t| if (t.ndim != 1) return core.refusing("an rms norm weight that is not 1-d, which MLX refuses", error.TensorShape);
    var d = x.dtype;
    if (w) |t| d = ops.promoteTypes(d, t.dtype);
    if (!dtype_rule.isFloat(d)) return core.refusing("an rms norm in a dtype that is not a float, which MLX refuses", error.TensorDtype);
    const px = try dtype_rule.as(x, d);
    defer core.release(px);
    const pw = try paramOr(w, 1, d);
    defer core.release(pw);
    return stock.rmsNorm(px, pw, eps);
}

pub fn mlx_erf(res: *A, a: A, _: S) c_int {
    return op1("erf", res, a, onFloat(stock.erf), .{});
}
pub fn mlx_power(res: *A, a: A, b: A, _: S) c_int {
    return op2("power", res, a, b, powerOf, .{});
}

/// MLX's `power`: both operands in their promoted dtype, through MLX's Power kernel for it.
fn powerOf(x: *Tensor, y: *Tensor) core.Error!*Tensor {
    const d = ops.promoteTypes(x.dtype, y.dtype);
    const px = try dtype_rule.as(x, d);
    defer core.release(px);
    const py = try dtype_rule.as(y, d);
    defer core.release(py);
    return ops.binary(.power, px, py);
}

pub fn mlx_tanh(res: *A, a: A, _: S) c_int {
    return op1("tanh", res, a, onFloat(stock.tanh), .{});
}
pub fn mlx_cos(res: *A, a: A, _: S) c_int {
    return op1("cos", res, a, onFloat(stock.cos), .{});
}
pub fn mlx_sin(res: *A, a: A, _: S) c_int {
    return op1("sin", res, a, onFloat(stock.sin), .{});
}
pub fn mlx_sign(res: *A, a: A, _: S) c_int {
    return op1("sign", res, a, stock.sign, .{});
}
pub fn mlx_log1p(res: *A, a: A, _: S) c_int {
    return op1("log1p", res, a, onFloat(stock.log1p), .{});
}

inline fn cstrEql(s: [*:0]const u8, comptime lit: [:0]const u8) bool {
    inline for (lit, 0..) |ch, i| {
        if (s[i] != ch) return false;
    }
    return s[lit.len] == 0;
}

inline fn parseQuantMode(comptime ModeT: type, mode: [*:0]const u8) ?ModeT {
    return switch (mode[0]) {
        'a' => if (cstrEql(mode, "affine")) .affine else null,
        'm' => if (cstrEql(mode, "mxfp4")) .mxfp4 else if (cstrEql(mode, "mxfp8")) .mxfp8 else null,
        else => null,
    };
}

pub fn mlx_quantized_matmul(res: *A, x: A, w: A, scales: A, biases: A, transpose_w: bool, group_size: mlx.mlx_optional_int, bits: mlx.mlx_optional_int, mode: [*:0]const u8, _: S) c_int {
    const what = parseQuantMode(quantized.Mode, mode) orelse return fail("quantized_matmul", core.refusing("a mode other than affine, mxfp4 and mxfp8 (nvfp4) is not ported", error.TensorUnsupported));
    if (!transpose_w) return fail("quantized_matmul", core.refusing("a weight that is not transposed is not ported", error.TensorUnsupported));
    // `quantization_params_from_mode`: affine defaults to 64 and 4, the mx modes have their own.
    const group = widthOf(group_size, if (what == .affine) 64 else 32) orelse return negativeWidth("quantized_matmul");
    const width = widthOf(bits, switch (what) {
        .affine, .mxfp4 => 4,
        .mxfp8 => 8,
    }) orelse return negativeWidth("quantized_matmul");
    const tx = core.take(x) catch |e| return fail("quantized_matmul", e);
    defer core.release(tx);
    const tw = core.take(w) catch |e| return fail("quantized_matmul", e);
    defer core.release(tw);
    const ts = core.take(scales) catch |e| return fail("quantized_matmul", e);
    defer core.release(ts);
    const tb: ?*Tensor = if (biases.ctx != null) core.take(biases) catch |e| return fail("quantized_matmul", e) else null;
    defer if (tb) |b| core.release(b);
    const pr = quantizedOperands(what, tx, ts, tb) catch |e| return fail("quantized_matmul", e);
    defer pr.release();
    return put(res, quantized.quantizedMatmul(pr.x, tw, pr.scales, pr.biases, what, group, width) catch |e| return fail("quantized_matmul", e));
}

/// The operands of a quantized product in the dtype MLX computes it in: an affine one in `promote_types(x, scales)`,
/// x, scales and biases cast to it; an mx one as given.
const Promoted = struct {
    x: *Tensor,
    scales: *Tensor,
    biases: ?*Tensor,

    fn release(self: Promoted) void {
        core.release(self.x);
        core.release(self.scales);
        if (self.biases) |b| core.release(b);
    }
};

fn quantizedOperands(mode: quantized.Mode, x: *Tensor, scales: *Tensor, biases: ?*Tensor) core.Error!Promoted {
    const d = if (mode == .affine)
        dtype_rule.promoteFloats(x.dtype, scales.dtype) orelse return core.refusing("an affine product over a non-float x or scales, which MLX refuses", error.TensorDtype)
    else
        x.dtype;
    const px = try dtype_rule.as(x, d);
    errdefer core.release(px);
    const ps = if (mode == .affine) try dtype_rule.as(scales, d) else try core.share(scales);
    errdefer core.release(ps);
    const pb: ?*Tensor = if (biases) |b| (if (mode == .affine) try dtype_rule.as(b, d) else try core.share(b)) else null;
    return .{ .x = px, .scales = ps, .biases = pb };
}

pub fn mlx_gather_qmm(res: *A, x: A, w: A, scales: A, biases: A, lhs_indices: A, rhs_indices: A, transpose_w: bool, group_size: mlx.mlx_optional_int, bits: mlx.mlx_optional_int, mode: [*:0]const u8, sorted_indices: bool, _: S) c_int {
    const what = parseQuantMode(quantized.Mode, mode) orelse return fail("gather_qmm", core.refusing("a mode other than affine, mxfp4 and mxfp8 (nvfp4) is not ported", error.TensorUnsupported));
    if (!transpose_w) return fail("gather_qmm", core.refusing("a weight that is not transposed is not ported", error.TensorUnsupported));
    const group = widthOf(group_size, if (what == .affine) 64 else 32) orelse return negativeWidth("gather_qmm");
    const width = widthOf(bits, switch (what) {
        .affine, .mxfp4 => 4,
        .mxfp8 => 8,
    }) orelse return negativeWidth("gather_qmm");
    const tx = core.take(x) catch |e| return fail("gather_qmm", e);
    defer core.release(tx);
    const tw = core.take(w) catch |e| return fail("gather_qmm", e);
    defer core.release(tw);
    const ts = core.take(scales) catch |e| return fail("gather_qmm", e);
    defer core.release(ts);
    const tb: ?*Tensor = if (biases.ctx != null) core.take(biases) catch |e| return fail("gather_qmm", e) else null;
    defer if (tb) |b| core.release(b);
    const pr = quantizedOperands(what, tx, ts, tb) catch |e| return fail("gather_qmm", e);
    defer pr.release();
    const tl: ?*Tensor = if (lhs_indices.ctx != null) core.take(lhs_indices) catch |e| return fail("gather_qmm", e) else null;
    defer if (tl) |t| core.release(t);
    const tr: ?*Tensor = if (rhs_indices.ctx != null) core.take(rhs_indices) catch |e| return fail("gather_qmm", e) else null;
    defer if (tr) |t| core.release(t);
    return put(res, quantized.gatherQmm(pr.x, tw, pr.scales, pr.biases, tl, tr, what, group, width, sorted_indices) catch |e| return fail("gather_qmm", e));
}

pub fn mlx_gather_mm(res: *A, a: A, b: A, lhs_indices: A, rhs_indices: A, sorted_indices: bool, _: S) c_int {
    const ta = core.take(a) catch |e| return fail("gather_mm", e);
    defer core.release(ta);
    const tb = core.take(b) catch |e| return fail("gather_mm", e);
    defer core.release(tb);
    const tl: ?*Tensor = if (lhs_indices.ctx != null) core.take(lhs_indices) catch |e| return fail("gather_mm", e) else null;
    defer if (tl) |t| core.release(t);
    const tr: ?*Tensor = if (rhs_indices.ctx != null) core.take(rhs_indices) catch |e| return fail("gather_mm", e) else null;
    defer if (tr) |t| core.release(t);
    return put(res, gather_mm.gatherMm(ta, tb, tl, tr, sorted_indices) catch |e| return fail("gather_mm", e));
}

pub fn mlx_fast_scaled_dot_product_attention(res: *A, queries: A, keys: A, values: A, scale: f32, mask_mode: [*:0]const u8, mask_arr: A, sinks: A, force_fused: bool, s: S) c_int {
    const what = "scaled_dot_product_attention";
    const kind: attention.MaskKind = switch (mask_mode[0]) {
        0 => if (mask_arr.ctx != null) .array else .none,
        'c' => if (cstrEql(mask_mode, "causal")) .causal else return fail(what, core.refusing("a mask mode MLX does not name", error.TensorUnsupported)),
        'a' => if (cstrEql(mask_mode, "array")) .array else return fail(what, core.refusing("a mask mode MLX does not name", error.TensorUnsupported)),
        else => return fail(what, core.refusing("a mask mode MLX does not name", error.TensorUnsupported)),
    };
    if ((kind == .array) != (mask_arr.ctx != null)) return fail(what, core.refusing("a mask array that does not match its mode", error.TensorUnsupported));
    const q = core.take(queries) catch |e| return fail(what, e);
    defer core.release(q);
    const k = core.take(keys) catch |e| return fail(what, e);
    defer core.release(k);
    const v = core.take(values) catch |e| return fail(what, e);
    defer core.release(v);
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or k.shape[1] == 0 or @rem(q.shape[1], k.shape[1]) != 0) return fail(what, error.TensorShape);
    if (k.dtype != q.dtype or v.dtype != q.dtype) return fail(what, core.refusing("queries, keys and values of mixed dtypes", error.TensorUnsupported));
    if (sinks.ctx != null) {
        const sk = core.take(sinks) catch |e| return fail(what, e);
        defer core.release(sk);
        if (sk.ndim != 1 or sk.shape[0] != q.shape[1]) return fail(what, error.TensorShape);
        if (force_fused) return fail(what, core.refusing("sinks are not ported", error.TensorUnsupported));
    }
    const g = @import("matmul.zig").gpu() catch |e| return fail(what, e);
    const ask: attention.Ask = .{
        .q_len = @intCast(q.shape[2]),
        .k_len = @intCast(k.shape[2]),
        .heads = @intCast(q.shape[1]),
        .kv_heads = @intCast(k.shape[1]),
        .q_dim = @intCast(q.shape[3]),
        .v_dim = @intCast(v.shape[3]),
        .dtype = q.dtype,
        .mask = kind,
        .force_fused = force_fused,
    };
    const route = attention.routeOf(g, ask);
    const use_fallback = switch (route) {
        .invalid => |why| return fail(what, core.refusing(why, error.TensorUnsupported)),
        .fallback => true,
        .vector, .full => blk: {
            if (sinks.ctx != null) break :blk true;
            if (kind == .array) {
                if (force_fused) return fail(what, core.refusing("a fused attention kernel with an array mask is not ported", error.TensorUnsupported));
                break :blk true;
            }
            if (!force_fused and !attention.canServe(g, ask)) break :blk true;
            break :blk false;
        },
    };
    if (use_fallback) {
        const mask_type: mlx.mlx_dtype = if (kind == .array) blk: {
            const m = core.take(mask_arr) catch |e| return fail(what, e);
            defer core.release(m);
            break :blk m.dtype;
        } else .bool_;
        return attentionChain(res, .{ queries, keys, values }, .{ q.shape[0], q.shape[1], q.shape[2], q.shape[3], k.shape[1], k.shape[2], v.shape[3] }, q.dtype, scale, kind, mask_arr, mask_type, sinks, s);
    }
    return put(res, attention.attention(q, k, v, scale, kind == .causal) catch |e| return fail(what, e));
}

/// `fast::scaled_dot_product_attention`'s `fallback` (mlx/fast.cpp) with the mask MLX hands it, op for op on the
/// engine's own routes, so each step has the bytes and dtype it has under MLX. `dims`: B, H, qL, D, kv heads, kL, vD.
fn attentionChain(res: *A, qkv: [3]A, dims: [7]c_int, dtype: mlx.mlx_dtype, scale: f32, kind: attention.MaskKind, mask_in: A, mask_type: mlx.mlx_dtype, sinks_in: A, s: S) c_int {
    var held: [32]A = undefined;
    var n_held: usize = 0;
    defer for (held[0..n_held]) |a| {
        _ = mlx_array_free(a);
    };
    const Chain = struct {
        held: *[32]A,
        n: *usize,
        /// A fresh result slot: a route frees what its result slot held before.
        fn slot(c: @This()) *A {
            c.held[c.n.*] = .{};
            return &c.held[c.n.*];
        }
        fn keep(c: @This(), rc: c_int) error{Chain}!A {
            if (rc != 0) return error.Chain;
            c.n.* += 1;
            return c.held[c.n.* - 1];
        }
    };
    const c: Chain = .{ .held = &held, .n = &n_held };
    const out = attentionSteps(c, qkv, dims, dtype, scale, kind, mask_in, mask_type, sinks_in, s) catch return 1;
    if (res.ctx != null) _ = mlx_array_free(res.*);
    res.* = out;
    n_held -= 1;
    return 0;
}

fn attentionSteps(c: anytype, qkv: [3]A, dims: [7]c_int, dtype: mlx.mlx_dtype, scale: f32, kind: attention.MaskKind, mask_in: A, mask_type: mlx.mlx_dtype, sinks_in: A, s: S) error{Chain}!A {
    const b, const heads, const q_len, const q_dim, const kv_heads, const k_len, const v_dim = dims;
    const repeats = @divExact(heads, kv_heads);
    // fast.cpp before the fallback: an additive mask in the output dtype, broadcast to [B, H, qL, kL].
    var mask: A = .{};
    if (kind == .array) {
        const typed = if (mask_type == .bool_) mask_in else try c.keep(mlx_astype(c.slot(), mask_in, dtype, s));
        mask = try c.keep(mlx_broadcast_to(c.slot(), typed, &[_]c_int{ b, heads, q_len, k_len }, 4, s));
    }
    const scale_f = mlx_array_new_float(scale);
    defer _ = mlx_array_free(scale_f);
    const scale_t = try c.keep(mlx_astype(c.slot(), scale_f, dtype, s));
    var q = try c.keep(mlx_multiply(c.slot(), scale_t, qkv[0], s));
    var k = qkv[1];
    var v = qkv[2];
    if (repeats > 1) {
        q = try c.keep(mlx_reshape(c.slot(), q, &[_]c_int{ b, kv_heads, repeats, q_len, q_dim }, 5, s));
        k = try c.keep(mlx_expand_dims(c.slot(), k, 2, s));
        v = try c.keep(mlx_expand_dims(c.slot(), v, 2, s));
    }
    const rank: usize = if (repeats > 1) 5 else 4;
    var swap: [5]c_int = .{ 0, 1, 2, 3, 4 };
    std.mem.swap(c_int, &swap[rank - 1], &swap[rank - 2]);
    const kt = try c.keep(mlx_transpose_axes(c.slot(), k, &swap, rank, s));
    var scores = try c.keep(mlx_matmul(c.slot(), q, kt, s));
    if (kind != .none) {
        var m = mask;
        var keep_rows = mask_type == .bool_;
        if (kind == .causal) {
            const offset = k_len - q_len;
            const qi = try c.keep(mlx_arange(c.slot(), @floatFromInt(offset), @floatFromInt(q_len + offset), 1, .int32, s));
            const ki = try c.keep(mlx_arange(c.slot(), 0, @floatFromInt(k_len), 1, .int32, s));
            const qc = try c.keep(mlx_expand_dims(c.slot(), qi, 1, s));
            const kr = try c.keep(mlx_expand_dims(c.slot(), ki, 0, s));
            m = try c.keep(mlx_greater_equal(c.slot(), qc, kr, s));
            keep_rows = true;
        } else if (repeats > 1) {
            m = try c.keep(mlx_reshape(c.slot(), m, &[_]c_int{ b, kv_heads, repeats, q_len, k_len }, 5, s));
        }
        if (keep_rows) {
            const low_f = mlx_array_new_float(lowest(dtype));
            defer _ = mlx_array_free(low_f);
            const low = try c.keep(mlx_astype(c.slot(), low_f, dtype, s));
            scores = try c.keep(mlx_where(c.slot(), m, scores, low, s));
        } else {
            scores = try c.keep(mlx_add(c.slot(), scores, m, s));
        }
    }
    if (sinks_in.ctx != null) {
        const scores_f32 = if (dtype == .float32) scores else try c.keep(mlx_astype(c.slot(), scores, .float32, s));
        const sk_f32 = try c.keep(mlx_astype(c.slot(), sinks_in, .float32, s));
        const sk_shape: [5]c_int = if (repeats > 1) .{ 1, kv_heads, repeats, 1, 1 } else .{ 1, heads, 1, 1, 0 };
        const sk_bcast: [5]c_int = if (repeats > 1) .{ b, kv_heads, repeats, q_len, 1 } else .{ b, heads, q_len, 1, 0 };
        const sk_r = try c.keep(mlx_reshape(c.slot(), sk_f32, &sk_shape, rank, s));
        const sk_b = try c.keep(mlx_broadcast_to(c.slot(), sk_r, &sk_bcast, rank, s));
        const pair = [_]A{ scores_f32, sk_b };
        const vec = mlx_vector_array_new_data(&pair, 2);
        if (vec.ctx == null) return error.Chain;
        defer _ = mlx_vector_array_free(vec);
        scores = try c.keep(mlx_concatenate_axis(c.slot(), vec, -1, s));
    }
    var weights = try c.keep(mlx_softmax_axis(c.slot(), scores, -1, true, s));
    if (sinks_in.ctx != null) {
        const starts: [5]c_int = .{ 0, 0, 0, 0, 0 };
        const stops: [5]c_int = if (repeats > 1) .{ b, kv_heads, repeats, q_len, k_len } else .{ b, heads, q_len, k_len, 0 };
        const strides: [5]c_int = .{ 1, 1, 1, 1, 1 };
        weights = try c.keep(mlx_slice(c.slot(), weights, &starts, rank, &stops, rank, &strides, rank, s));
        if (dtype != .float32) weights = try c.keep(mlx_astype(c.slot(), weights, dtype, s));
    }
    var out = try c.keep(mlx_matmul(c.slot(), weights, v, s));
    if (repeats > 1) out = try c.keep(mlx_reshape(c.slot(), out, &[_]c_int{ b, heads, q_len, v_dim }, 4, s));
    return out;
}

/// `finfo(dtype).min`: the lowest finite value.
fn lowest(dtype: mlx.mlx_dtype) f32 {
    return switch (dtype) {
        .float16 => -65504.0,
        .bfloat16 => -3.3895313892515355e38,
        else => -std.math.floatMax(f32),
    };
}

pub fn mlx_dequantize(res: *A, w: A, scales: A, biases: A, group_size: mlx.mlx_optional_int, bits: mlx.mlx_optional_int, mode: [*:0]const u8, global_scale: A, dtype: mlx.mlx_optional_dtype, _: S) c_int {
    const what = parseQuantMode(stock.QuantMode, mode) orelse return fail("dequantize", core.refusing("a mode other than affine, mxfp4 and mxfp8 (nvfp4) is not ported", error.TensorUnsupported));
    const tw = core.take(w) catch |e| return fail("dequantize", e);
    defer core.release(tw);
    const ts = core.take(scales) catch |e| return fail("dequantize", e);
    defer core.release(ts);
    const tb: ?*Tensor = if (biases.ctx != null) core.take(biases) catch |e| return fail("dequantize", e) else null;
    defer if (tb) |t| core.release(t);
    const tg: ?*Tensor = if (global_scale.ctx != null) core.take(global_scale) catch |e| return fail("dequantize", e) else null;
    defer if (tg) |t| core.release(t);
    const group = widthOf(group_size, switch (what) {
        .affine => 64,
        .mxfp4, .mxfp8 => 32,
    }) orelse return negativeWidth("dequantize");
    const width = widthOf(bits, if (what == .mxfp8) 8 else 4) orelse return negativeWidth("dequantize");
    const out_type = if (dtype.has_value) dtype.value else if (what == .affine) ts.dtype else .float32;
    return put(res, stock.dequantize(tw, ts, tb, group, width, what, tg, out_type) catch |e| return fail("dequantize", e));
}

/// Affine only: the float modes' quantizers are not the engine's.
pub fn mlx_quantize(res: *V, w: A, group_size: mlx.mlx_optional_int, bits: mlx.mlx_optional_int, mode: [*:0]const u8, global_scale: A, _: S) c_int {
    const what = parseQuantMode(stock.QuantMode, mode) orelse return fail("quantize", core.refusing("a mode MLX does not name", error.TensorUnsupported));
    if (what != .affine or global_scale.ctx != null) return fail("quantize", core.refusing("only the affine quantizer is ported", error.TensorUnsupported));
    const tw = core.take(w) catch |e| return fail("quantize", e);
    defer core.release(tw);
    const group = widthOf(group_size, 64) orelse return negativeWidth("quantize");
    const width = widthOf(bits, 4) orelse return negativeWidth("quantize");
    const parts = stock.quantize(tw, group, width) catch |e| return fail("quantize", e);
    return putVec("quantize", res, &parts);
}

pub fn mlx_take_along_axis(res: *A, a: A, indices: A, axis: c_int, _: S) c_int {
    return op2("take_along_axis", res, a, indices, ops.takeAlong, .{axis});
}

pub fn mlx_sort_axis(res: *A, a: A, axis: c_int, _: S) c_int {
    return op1("sort", res, a, sortOf, .{axis});
}

fn sortOf(x: *Tensor, axis: c_int) core.Error!*Tensor {
    return sorting.sort(x, axis, false);
}

pub fn mlx_argsort_axis(res: *A, a: A, axis: c_int, _: S) c_int {
    return op1("argsort", res, a, argsortOf, .{axis});
}

fn argsortOf(x: *Tensor, axis: c_int) core.Error!*Tensor {
    return sorting.sort(x, axis, true);
}

pub fn mlx_cumsum(res: *A, a: A, axis: c_int, reverse: bool, inclusive: bool, _: S) c_int {
    return op1("cumsum", res, a, cumsumOf, .{ axis, reverse, inclusive });
}

fn cumsumOf(x: *Tensor, axis: c_int, reverse: bool, inclusive: bool) core.Error!*Tensor {
    const t = try dtype_rule.as(x, dtype_rule.cumsumOf(x.dtype));
    defer core.release(t);
    return scan.cumsum(t, axis, reverse, inclusive);
}

pub fn mlx_put_along_axis(res: *A, a: A, indices: A, values: A, axis: c_int, _: S) c_int {
    const t = core.take(a) catch |e| return fail("put_along_axis", e);
    defer core.release(t);
    const idx = core.take(indices) catch |e| return fail("put_along_axis", e);
    defer core.release(idx);
    const v = core.take(values) catch |e| return fail("put_along_axis", e);
    defer core.release(v);
    return put(res, ops.putAlong(t, idx, v, axis) catch |e| return fail("put_along_axis", e));
}

/// `mlx_put_along_axis` written into `a`'s own bytes (`ops.putAlongInPlace`): its caller holds the only handle of `a`.
pub fn putAlongInPlace(a: A, indices: A, values: A, axis: c_int) core.Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_putAlongInPlace", @TypeOf(putAlongInPlace), .{ a, indices, values, axis });
    const t = try core.take(a);
    defer core.release(t);
    const idx = try core.take(indices);
    defer core.release(idx);
    const v = try core.take(values);
    defer core.release(v);
    try ops.putAlongInPlace(t, idx, v, axis);
}

pub fn mlx_pad(res: *A, a: A, axes: [*]const c_int, n_axes: usize, low: [*]const c_int, n_low: usize, high: [*]const c_int, n_high: usize, pad_value: A, mode: [*:0]const u8, _: S) c_int {
    if (!cstrEql(mode, "constant")) return fail("pad", core.refusing("a pad mode other than constant", error.TensorUnsupported));
    return op2("pad", res, a, pad_value, padOf, .{ axes[0..n_axes], low[0..n_low], high[0..n_high] });
}

fn padOf(x: *Tensor, value: *Tensor, axes: []const c_int, low: []const c_int, high: []const c_int) core.Error!*Tensor {
    return ops.pad(x, axes, low, high, value);
}

pub fn mlx_repeat_axis(res: *A, a: A, repeats: c_int, axis: c_int, _: S) c_int {
    return op1("repeat", res, a, ops.repeat, .{ repeats, axis });
}

pub fn mlx_stack_axis(res: *A, arrays: V, axis: c_int, _: S) c_int {
    const parts = takeAll(arrays) catch |e| return fail("stack", e);
    defer releaseAll(parts);
    return put(res, ops.stack(parts, axis) catch |e| return fail("stack", e));
}

pub fn mlx_slice_update(res: *A, src: A, update: A, start: [*]const c_int, n_start: usize, stop: [*]const c_int, n_stop: usize, step: [*]const c_int, n_step: usize, _: S) c_int {
    for (step[0..n_step]) |s| {
        if (s != 1) return fail("slice_update", core.refusing("a slice update with a step other than 1", error.TensorUnsupported));
    }
    return op2("slice_update", res, src, update, ops.sliceUpdate, .{ start[0..n_start], stop[0..n_stop] });
}

pub fn mlx_concatenate_axis(res: *A, arrays: V, axis: c_int, _: S) c_int {
    const parts = takeAll(arrays) catch |e| return fail("concatenate", e);
    defer releaseAll(parts);
    return put(res, ops.concatenate(parts, axis) catch |e| return fail("concatenate", e));
}

pub fn mlx_take_axis(res: *A, a: A, indices: A, axis: c_int, _: S) c_int {
    return op2("take", res, a, indices, ops.take, .{axis});
}

pub fn mlx_arange(res: *A, start: f64, stop: f64, step: f64, dtype: mlx.mlx_dtype, _: S) c_int {
    return put(res, ops.arange(start, stop, step, dtype) catch |e| return fail("arange", e));
}

pub fn mlx_zeros(res: *A, dims: [*]const c_int, n: usize, dtype: mlx.mlx_dtype, _: S) c_int {
    return put(res, ops.zeros(dims[0..n], dtype) catch |e| return fail("zeros", e));
}

/// A buffer whose rows the caller writes before it reads them (`ops.reserve`): `mlx_zeros` without the fill.
pub fn reserve(res: *A, dims: []const c_int, dtype: mlx.mlx_dtype) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_reserve", @TypeOf(reserve), .{ res, dims, dtype });
    return put(res, ops.reserve(dims, dtype) catch |e| return fail("reserve", e));
}

/// `mlx_zeros` written on the GPU (`ops.zerosOnGpu`), off the host ring.
pub fn zerosOnGpu(res: *A, dims: []const c_int, dtype: mlx.mlx_dtype) c_int {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("route_zerosOnGpu", @TypeOf(zerosOnGpu), .{ res, dims, dtype });
    return put(res, ops.zerosOnGpu(dims, dtype) catch |e| return fail("zeros_gpu", e));
}

// ── Random numbers ──

const no_key = "a draw needs a key: the engine keeps no key sequence";

pub fn mlx_random_key(res: *A, seed: u64) c_int {
    return put(res, random.keyFromSeed(seed) catch |e| return fail("random_key", e));
}

pub fn mlx_random_bits(res: *A, dims: [*]const c_int, n: usize, width: c_int, key: A, _: S) c_int {
    if (key.ctx == null) return refuse("mlx_random_bits", no_key);
    const k = core.take(key) catch |e| return fail("random_bits", e);
    defer core.release(k);
    return put(res, random.bits(dims[0..n], width, k) catch |e| return fail("random_bits", e));
}

pub fn mlx_random_uniform(res: *A, low: A, high: A, dims: [*]const c_int, n: usize, dtype: mlx.mlx_dtype, key: A, _: S) c_int {
    if (key.ctx == null) return refuse("mlx_random_uniform", no_key);
    const k = core.take(key) catch |e| return fail("random_uniform", e);
    defer core.release(k);
    const lo = core.take(low) catch |e| return fail("random_uniform", e);
    defer core.release(lo);
    const hi = core.take(high) catch |e| return fail("random_uniform", e);
    defer core.release(hi);
    return put(res, random.uniform(lo, hi, dims[0..n], dtype, k) catch |e| return fail("random_uniform", e));
}

var unseeded_normal_seq: std.atomic.Value(u64) = .init(0x5054_1EED_0000_0001);

pub fn mlx_random_normal(res: *A, dims: [*]const c_int, n: usize, dtype: mlx.mlx_dtype, loc: f32, scale: f32, key: A, _: S) c_int {
    const k = if (key.ctx != null)
        core.take(key) catch |e| return fail("random_normal", e)
    else
        random.keyFromSeed(unseeded_normal_seq.fetchAdd(0x9E37_79B9_7F4A_7C15, .monotonic)) catch |e| return fail("random_normal", e);
    defer core.release(k);
    return put(res, random.normal(dims[0..n], dtype, loc, scale, k) catch |e| return fail("random_normal", e));
}

pub fn mlx_random_randint(res: *A, low: A, high: A, dims: [*]const c_int, n: usize, dtype: mlx.mlx_dtype, key: A, _: S) c_int {
    if (key.ctx == null) return refuse("mlx_random_randint", no_key);
    const k = core.take(key) catch |e| return fail("random_randint", e);
    defer core.release(k);
    const lo = core.take(low) catch |e| return fail("random_randint", e);
    defer core.release(lo);
    const hi = core.take(high) catch |e| return fail("random_randint", e);
    defer core.release(hi);
    return put(res, random.randint(lo, hi, dims[0..n], dtype, k) catch |e| return fail("random_randint", e));
}

pub fn mlx_random_categorical(res: *A, logits: A, axis: c_int, key: A, _: S) c_int {
    if (key.ctx == null) return refuse("mlx_random_categorical", no_key);
    const k = core.take(key) catch |e| return fail("random_categorical", e);
    defer core.release(k);
    const x = core.take(logits) catch |e| return fail("random_categorical", e);
    defer core.release(x);
    return put(res, random.categorical(x, axis, k) catch |e| return fail("random_categorical", e));
}

// ── Custom kernels ──

/// A kernel, a config or a list of names made while the engine is on is an object of the engine's, its handle the
/// pointer with the low bit as a tensor's is: making and filling one calls nothing in MLX. MLX's own object (the twin,
/// `mlx.zig`) is made when one first launches on MLX's side.
pub fn isKernel(k: mlx.mlx_fast_metal_kernel) bool {
    return @intFromPtr(k.ctx) & 1 != 0;
}

pub fn isConfig(c: mlx.mlx_fast_metal_kernel_config) bool {
    return @intFromPtr(c.ctx) & 1 != 0;
}

pub fn isStrings(v: mlx.mlx_vector_string) bool {
    return @intFromPtr(v.ctx) & 1 != 0;
}

pub fn kernelOf(k: mlx.mlx_fast_metal_kernel) *kernel.Def {
    return @ptrFromInt(@intFromPtr(k.ctx) & ~@as(usize, 1));
}

pub fn configOf(c: mlx.mlx_fast_metal_kernel_config) *kernel.Config {
    return @ptrFromInt(@intFromPtr(c.ctx) & ~@as(usize, 1));
}

const Strings = struct { items: [][:0]u8 };

fn stringsOf(v: mlx.mlx_vector_string) *Strings {
    return @ptrFromInt(@intFromPtr(v.ctx) & ~@as(usize, 1));
}

/// A list of `n` names of the engine's own, copied; a null handle when memory is short.
pub fn stringsNew(texts: ?[*]const [*:0]const u8, n: usize) mlx.mlx_vector_string {
    const v = gpa.create(Strings) catch return .{};
    v.items = gpa.alloc([:0]u8, n) catch {
        gpa.destroy(v);
        return .{};
    };
    for (0..n) |i| v.items[i] = gpa.dupeSentinel(u8, std.mem.span(texts.?[i]), 0) catch {
        for (v.items[0..i]) |held| gpa.free(held);
        gpa.free(v.items);
        gpa.destroy(v);
        return .{};
    };
    return .{ .ctx = @ptrFromInt(@intFromPtr(v) | 1) };
}

pub fn stringsFree(v: mlx.mlx_vector_string) void {
    const held = stringsOf(v);
    for (held.items) |text| gpa.free(text);
    gpa.free(held.items);
    gpa.destroy(held);
}

pub fn stringsItems(v: mlx.mlx_vector_string) []const [:0]u8 {
    return stringsOf(v).items;
}

/// A kernel of the engine's own, as its maker gave it; a null handle with the reason latched when it cannot be held.
pub fn kernelNative(name: [*:0]const u8, input_names: mlx.mlx_vector_string, output_names: mlx.mlx_vector_string, source: [*:0]const u8, header: [*:0]const u8, ensure_row_contiguous: bool, atomic_outputs: bool) mlx.mlx_fast_metal_kernel {
    var ins: [kernel.max_inputs][]const u8 = undefined;
    var outs: [kernel.max_outputs][]const u8 = undefined;
    const n_in = names(input_names, &ins) orelse return noKernel();
    const n_out = names(output_names, &outs) orelse return noKernel();
    const def = kernel.Def.create(std.mem.span(name), ins[0..n_in], outs[0..n_out], std.mem.span(source), std.mem.span(header), ensure_row_contiguous, atomic_outputs) catch return noKernel();
    return .{ .ctx = @ptrFromInt(@intFromPtr(def) | 1) };
}

fn noKernel() mlx.mlx_fast_metal_kernel {
    _ = refuse("mlx_fast_metal_kernel_new", "more inputs or outputs than a kernel of the engine holds, or no memory");
    return .{};
}

/// A config of the engine's own, empty; a null handle when memory is short.
pub fn configNew() mlx.mlx_fast_metal_kernel_config {
    const c = spare_configs.pop() orelse (gpa.create(kernel.Config) catch return .{});
    c.* = .{};
    return .{ .ctx = @ptrFromInt(@intFromPtr(c) | 1) };
}

pub fn configFree(c: mlx.mlx_fast_metal_kernel_config) void {
    const held = configOf(c);
    spare_configs.append(gpa, held) catch gpa.destroy(held);
}

pub fn configOutput(c: mlx.mlx_fast_metal_kernel_config, dims: [*]const c_int, n: usize, dtype: mlx.mlx_dtype) c_int {
    configOf(c).addOutput(dims[0..n], dtype) catch return refuse("mlx_fast_metal_kernel_config_add_output_arg", "more outputs or dimensions than a config of the engine holds");
    return 0;
}

pub fn configTemplate(c: mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, value: kernel.TemplateValue) c_int {
    configOf(c).addTemplate(std.mem.span(name), value) catch return refuse("mlx_fast_metal_kernel_config_add_template_arg", "more template arguments, or a longer name, than a config of the engine holds");
    return 0;
}

fn names(v: mlx.mlx_vector_string, out: [][]const u8) ?usize {
    if (!isStrings(v)) return null;
    const items = stringsItems(v);
    if (items.len > out.len) return null;
    for (items, 0..) |text, i| out[i] = text;
    return items.len;
}

pub fn kernelFree(k: mlx.mlx_fast_metal_kernel) void {
    if (k.ctx == null) return;
    if (isKernel(k)) kernelOf(k).destroy();
}

pub fn liveKernelDefs() usize {
    return kernel.live_defs.load(.monotonic);
}

var spare_configs: std.ArrayList(*kernel.Config) = .empty;

pub fn mlx_fast_metal_kernel_apply(outputs: *V, k: mlx.mlx_fast_metal_kernel, inputs: V, c: mlx.mlx_fast_metal_kernel_config, _: S) c_int {
    return applyAs("kernel_apply", outputs, k, inputs, c, .fresh);
}

fn horizontalSigMatches(sig: *const [2 * kernel.max_inputs]u8, ins: []const *Tensor) bool {
    for (ins, 0..) |in, i| {
        const pass_tag: u8 = if (in.ndim == 0) 0 else 1;
        if (sig[2 * i] != @as(u8, @intCast(@backingInt(in.dtype))) or sig[2 * i + 1] != pass_tag) return false;
    }
    return true;
}

fn fillHorizontalSig(sig: *[2 * kernel.max_inputs]u8, ins: []const *Tensor) void {
    for (ins, 0..) |in, i| {
        sig[2 * i] = @intCast(@backingInt(in.dtype));
        sig[2 * i + 1] = if (in.ndim == 0) 0 else 1;
    }
}

/// Validates 32-byte `HorizontalGridParams` against launch grid geometry before GPU dispatch so
/// `emitFuseBranch` can never divide by zero (`ax==0`/`ay==0`/`bx==0`/`by==0`) or launch OOB TGs (`> na + nb`).
pub fn validateHorizontalGridParams(
    grid_params: *const metal_compose.HorizontalGridParams,
    grid_x: c_int,
    group_x: c_int,
) kernel.LaunchError!void {
    if (grid_x <= 0 or group_x <= 0) return error.TensorShape;
    if (grid_params.na == 0 and grid_params.nb == 0) return error.TensorShape;
    if (grid_params.na > 0 and (grid_params.ax == 0 or grid_params.ay == 0)) return error.TensorShape;
    if (grid_params.nb > 0 and (grid_params.bx == 0 or grid_params.by == 0)) return error.TensorShape;
    const gx: u64 = @intCast(grid_x);
    const tx: u64 = @intCast(group_x);
    const tgs_x = @divTrunc(gx + tx - 1, tx);
    const total_tgs = @as(u64, grid_params.na) + @as(u64, grid_params.nb);
    if (tgs_x > total_tgs) return error.TensorShape;
}

pub fn launchHorizontal(
    def: *kernel.Def,
    ins: []const *Tensor,
    cfg: *kernel.Config,
    grid_params: *const metal_compose.HorizontalGridParams,
    outs: []*Tensor,
) kernel.LaunchError!void {
    if (ins.len + 1 != def.inputs.len or cfg.n_out != def.outputs.len or outs.len != cfg.n_out or def.inputs.len > kernel.max_inputs or cfg.n_out > kernel.max_outputs) {
        return error.TensorShape;
    }
    inline for (0..3) |i| {
        if (cfg.grid[i] <= 0 or cfg.group[i] <= 0) return error.TensorShape;
    }
    try validateHorizontalGridParams(grid_params, cfg.grid[0], cfg.group[0]);
    if (def.has_shape_infos and ins.len < def.shape_infos.len and (def.shape_infos[ins.len][0] or def.shape_infos[ins.len][1] or def.shape_infos[ins.len][2])) {
        return core.refusing("horizontal kernel inline grid slot cannot bind shape/stride/ndim descriptors", error.TensorUnsupported);
    }
    const cp = kernel.ConstParams.of(grid_params.*);
    var tensor_slots: usize = cfg.n_out;
    for (ins, 0..) |in, i| {
        tensor_slots += 1;
        if (!def.has_shape_infos or in.ndim == 0 or i >= def.shape_infos.len) continue;
        for (def.shape_infos[i]) |want| {
            if (want) tensor_slots += 1;
        }
    }
    _ = try kernel.bindingSlotsWithConst(tensor_slots, cp);

    var bound: [kernel.max_inputs]*Tensor = undefined;
    var copied: [kernel.max_inputs]bool = @splat(false);
    var n_bound: usize = 0;
    defer for (bound[0..n_bound], copied[0..n_bound]) |t, c| {
        if (c) core.release(t);
    };
    for (ins) |in| {
        if (def.ensure_row_contiguous and !in.rowContiguous()) {
            bound[n_bound] = try ops.contiguousCopy(in);
            copied[n_bound] = true;
        } else bound[n_bound] = in;
        n_bound += 1;
    }

    const pipeline: metal.Pipeline = blk: {
        if (core.dryNoPipeline()) break :blk core.dry_pipeline;
        if (stock.noting == null and !core.dryOn()) {
            if (cfg.last) |last| {
                if (last.def == def.id and last.n_in == ins.len and horizontalSigMatches(&last.sig, bound[0..n_bound])) {
                    break :blk last.pipeline;
                }
            }
        }
        var rt_in: [kernel.max_inputs]custom.RuntimeInput = undefined;
        for (bound[0..n_bound], 0..) |in, i| {
            rt_in[i] = .{
                .name = def.inputs[i],
                .dtype = custom.Dtype.fromInt(@backingInt(in.dtype)) orelse return core.refusing("a horizontal kernel input dtype not supported on Cooler", error.TensorDtype),
                .scalar = in.ndim == 0,
            };
        }
        rt_in[n_bound] = .{
            .name = def.inputs[n_bound],
            .dtype = .uint32,
            .scalar = false,
        };
        var rt_out: [kernel.max_outputs]custom.Dtype = undefined;
        for (cfg.out_dtypes[0..cfg.n_out], 0..) |d, i| {
            rt_out[i] = custom.Dtype.fromInt(@backingInt(d)) orelse return core.refusing("a horizontal kernel output dtype not supported on Cooler", error.TensorDtype);
        }
        var rt_targs: [kernel.max_template_args]custom.RuntimeTarg = undefined;
        for (cfg.targs[0..cfg.n_targs], 0..) |*arg, i| {
            rt_targs[i] = .{
                .name = arg.name[0..arg.name_len],
                .value = switch (arg.value) {
                    .int => |v| .{ .int = v },
                    .boolean => |v| .{ .boolean = v },
                    .dtype => |d| .{ .dtype = custom.Dtype.fromInt(@backingInt(d)) orelse return core.refusing("a horizontal kernel template dtype not supported on Cooler", error.TensorDtype) },
                },
            };
        }
        var resolved: custom.Resolved = .{};
        if (!resolve_abi.resolve(def.name, rt_in[0 .. n_bound + 1], rt_out[0..cfg.n_out], rt_targs[0..cfg.n_targs], &resolved)) {
            log.err("[engine] horizontal kernel not in sushi.metallib: {s}\n", .{def.name});
            return error.MetalCompile;
        }
        var flags_buf: [custom.max_fc_bools]metal.Flag = undefined;
        var ints_buf: [custom.max_fc_ints]metal.IntConstant = undefined;
        const spec = kernel.Precompiled.fromResolved(&resolved, &flags_buf, &ints_buf, def.ensure_row_contiguous);
        const made = try kernel.precompiledPipeline(spec);
        if (stock.noting == null and !core.dryOn()) {
            var last: @TypeOf(cfg.last.?) = .{
                .def = def.id,
                .n_in = @intCast(n_bound),
                .sig = undefined,
                .pipeline = made,
            };
            fillHorizontalSig(&last.sig, bound[0..n_bound]);
            cfg.last = last;
        }
        break :blk made;
    };

    const t01 = std.math.mul(usize, @intCast(cfg.group[0]), @intCast(cfg.group[1])) catch return error.ThreadGroupTooLarge;
    const tg_threads = std.math.mul(usize, t01, @intCast(cfg.group[2])) catch return error.ThreadGroupTooLarge;
    if (!core.dryOn() and tg_threads > pipeline.max_threads) {
        log.err("[kernel] ThreadGroupTooLarge: {s} requested {d} threads/tg > max {d}\n", .{ def.name, tg_threads, pipeline.max_threads });
        return error.ThreadGroupTooLarge;
    }

    var made_outs: usize = 0;
    errdefer for (outs[0..made_outs]) |t| core.release(t);
    for (0..cfg.n_out) |i| {
        outs[i] = try core.freshOut(cfg.out_dtypes[i], cfg.out_shapes[i][0..cfg.out_ndims[i]]);
        made_outs += 1;
    }

    const p = try core.pass();
    p.pipeline(pipeline);
    var index: usize = 0;
    for (bound[0..n_bound], 0..) |in, i| {
        core.bind(p, in, index);
        index += 1;
        if (!def.has_shape_infos or in.ndim == 0 or i >= def.shape_infos.len) continue;
        if (def.shape_infos[i][0]) {
            p.bytes(std.mem.sliceAsBytes(in.shape[0..in.ndim]), index);
            index += 1;
        }
        if (def.shape_infos[i][1]) {
            var strides: [core.max_dims]i64 = undefined;
            for (in.strides[0..in.ndim], 0..) |st, ki| strides[ki] = @intCast(st);
            p.bytes(std.mem.sliceAsBytes(strides[0..in.ndim]), index);
            index += 1;
        }
        if (def.shape_infos[i][2]) {
            p.constant(@as(c_int, in.ndim), index);
            index += 1;
        }
    }
    // Inline 32 B HorizontalGridParams via ConstParams (`Pass.bytes`, zero arena allocation).
    p.bytes(cp.slice(), index);
    index += 1;
    for (outs) |out| {
        core.bindOut(p, out, index);
        index += 1;
    }
    const grid: metal.Size = .{ .x = @intCast(cfg.grid[0]), .y = @intCast(cfg.grid[1]), .z = @intCast(cfg.grid[2]) };
    core.dispatch(p, grid, .{
        .x = @min(@as(usize, @intCast(cfg.group[0])), grid.x),
        .y = @min(@as(usize, @intCast(cfg.group[1])), grid.y),
        .z = @min(@as(usize, @intCast(cfg.group[2])), grid.z),
    });
}

/// Applies a horizontally fused kernel with inline 32-byte `HorizontalGridParams` bound via
/// `kernel.ConstParams.of(...)` (`Pass.bytes`, zero arena allocation, zero grid FCs).
pub fn kernelApplyHorizontal(
    outputs: *V,
    k: mlx.mlx_fast_metal_kernel,
    inputs: V,
    c: mlx.mlx_fast_metal_kernel_config,
    _: S,
    grid_params: *const metal_compose.HorizontalGridParams,
) c_int {
    if (!isKernel(k)) return fail("kernel_apply_horizontal", core.refusing("the kernel was made before the engine was on", error.TensorUnsupported));
    if (!isConfig(c)) return fail("kernel_apply_horizontal", core.refusing("the config was made before the engine was on", error.TensorUnsupported));
    const def = kernelOf(k);
    const cfg = configOf(c);
    const ins = takeAll(inputs) catch |e| return fail("kernel_apply_horizontal", e);
    defer releaseAll(ins);
    var out_buf: [kernel.max_outputs]*Tensor = undefined;
    const outs = out_buf[0..cfg.n_out];
    launchHorizontal(def, ins, cfg, grid_params, outs) catch |e| {
        var buf: [96]u8 = undefined;
        return fail(std.fmt.bufPrint(&buf, "kernel_apply_horizontal {s}", .{def.name}) catch "kernel_apply_horizontal", e);
    };
    return putVec("kernel_apply_horizontal", outputs, outs);
}

/// `mlx_fast_metal_kernel_apply` with its one output written over `into`, a tensor of ours (`kernel.launchInto`); an
/// empty `into` makes the output fresh, bound as the launches written into it are (`kernel.launchDisjoint`).
pub fn kernelApplyInto(outputs: *V, k: mlx.mlx_fast_metal_kernel, inputs: V, c: mlx.mlx_fast_metal_kernel_config, into: A) c_int {
    if (into.ctx != null and !core.isOurs(into)) return fail("kernel_apply_into", core.refusing("the output to write over is not the engine's", error.TensorUnsupported));
    return applyAs("kernel_apply_into", outputs, k, inputs, c, if (into.ctx == null) .disjoint else .{ .into = into });
}

/// `mlx_fast_metal_kernel_apply` whose last output is the engine's counter page (`kernel.launchCounted`).
pub fn kernelApplyCounted(outputs: *V, k: mlx.mlx_fast_metal_kernel, inputs: V, c: mlx.mlx_fast_metal_kernel_config) c_int {
    return applyAs("kernel_apply_counted", outputs, k, inputs, c, .counted);
}

fn applyAs(comptime what: []const u8, outputs: *V, k: mlx.mlx_fast_metal_kernel, inputs: V, c: mlx.mlx_fast_metal_kernel_config, how: union(enum) { fresh, into: A, disjoint, counted }) c_int {
    if (!isKernel(k)) return fail(what, core.refusing("the kernel was made before the engine was on", error.TensorUnsupported));
    if (!isConfig(c)) return fail(what, core.refusing("the config was made before the engine was on", error.TensorUnsupported));
    const def = kernelOf(k);
    const cfg = configOf(c);
    const ins = takeAll(inputs) catch |e| return fail(what, e);
    defer releaseAll(ins);
    var out_buf: [kernel.max_outputs]*Tensor = undefined;
    const outs = out_buf[0..cfg.n_out];
    (switch (how) {
        .fresh => kernel.launch(def, ins, cfg, outs),
        .into => |t| blk: {
            const dst = core.ready(t) catch |e| break :blk e;
            break :blk kernel.launchInto(def, ins, cfg, outs, dst);
        },
        .disjoint => kernel.launchDisjoint(def, ins, cfg, outs),
        .counted => kernel.launchCounted(def, ins, cfg, outs),
    }) catch |e| {
        var buf: [96]u8 = undefined;
        return fail(std.fmt.bufPrint(&buf, what ++ " {s}", .{def.name}) catch what, e);
    };
    return putVec(what, outputs, outs);
}

/// A custom kernel's outputs written into the engine tensors `dsts` (`kernel.launchInPlace`).
pub fn kernelApplyInPlace(k: mlx.mlx_fast_metal_kernel, inputs: V, c: mlx.mlx_fast_metal_kernel_config, dsts: []const A) c_int {
    if (!isKernel(k)) return fail("kernel_apply_in_place", core.refusing("the kernel was made before the engine was on", error.TensorUnsupported));
    if (!isConfig(c)) return fail("kernel_apply_in_place", core.refusing("the config was made before the engine was on", error.TensorUnsupported));
    const def = kernelOf(k);
    const cfg = configOf(c);
    if (dsts.len > kernel.max_outputs) return fail("kernel_apply_in_place", error.TensorShape);
    var out_buf: [kernel.max_outputs]*Tensor = undefined;
    for (dsts, 0..) |d, i| {
        if (!core.isOurs(d)) return fail("kernel_apply_in_place", core.refusing("the destination to write in place is not the engine's", error.TensorUnsupported));
        out_buf[i] = core.ready(d) catch |e| return fail("kernel_apply_in_place", e);
    }
    const ins = takeAll(inputs) catch |e| return fail("kernel_apply_in_place", e);
    defer releaseAll(ins);
    kernel.launchInPlace(def, ins, cfg, out_buf[0..dsts.len]) catch |e| {
        var what: [96]u8 = undefined;
        return fail(std.fmt.bufPrint(&what, "kernel_apply_in_place {s}", .{def.name}) catch "kernel_apply_in_place", e);
    };
    return 0;
}

/// Test-only hooks for `src/tensor/route_test.zig`; empty in non-test builds so private routing state stays hidden.
pub const test_hooks = if (@import("build_options").test_seams) struct {
    pub fn activePtr() *bool {
        return &active;
    }

    pub fn holdsPtr() *u32 {
        return &holds;
    }

    pub fn depthPtr() *usize {
        return &depth;
    }

    pub fn turnSlotPtr() *?*BudgetSlot {
        return &turn_slot;
    }

    pub fn budgetSlotPtr() *?*BudgetSlot {
        return &budget_slot;
    }

    pub fn noModel() *const BudgetSlot {
        return &no_model;
    }

    pub fn layerNorm(x: *Tensor, w: ?*Tensor, b: ?*Tensor, eps: f32) core.Error!*Tensor {
        return layerNormOf(x, w, b, eps);
    }

    pub fn rmsNorm(x: *Tensor, w: ?*Tensor, eps: f32) core.Error!*Tensor {
        return rmsNormOf(x, w, eps);
    }
} else struct {};
