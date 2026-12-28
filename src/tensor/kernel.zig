//! Custom kernels on the engine: the kernel a caller made with `mlx_fast_metal_kernel_new`, launched on tensors of
//! ours. Every instantiation resolves exclusively to a precompiled function in `sushi.metallib` via `metallib_catalog`,
//! with zero runtime Metal source compilation; an unregistered kernel is refused by name.

const std = @import("std");
const build_options = @import("build_options");
const metal = @import("../metal.zig");
const log = @import("../log.zig");
const resolve_abi = @import("../metallib_resolve_abi.zig");
const custom = @import("metallib_custom.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");

const Tensor = core.Tensor;
const Dtype = core.Dtype;
const gpa = std.heap.c_allocator;

pub const max_outputs = 12;
pub const max_inputs = 32;
pub const max_template_args = 48;

pub const TemplateValue = union(enum) { int: c_int, boolean: bool, dtype: Dtype };

pub const TemplateArg = struct {
    name: [48]u8 = undefined,
    name_len: u8 = 0,
    value: TemplateValue,
};

/// One launch's outputs, grid, threadgroup and template values.
pub const Config = struct {
    out_shapes: [max_outputs][core.max_dims]c_int = undefined,
    out_ndims: [max_outputs]u8 = undefined,
    out_dtypes: [max_outputs]Dtype = undefined,
    n_out: usize = 0,
    grid: [3]c_int = .{ 1, 1, 1 },
    group: [3]c_int = .{ 1, 1, 1 },
    targs: [max_template_args]TemplateArg = undefined,
    n_targs: usize = 0,
    /// The pipeline of the last launch, for a config that outlives its launch. The outputs and template values only
    /// change through `addOutput` and `addTemplate`, which clear it; a launch checks the kernel and the inputs.
    last: ?Last = null,

    const Last = struct {
        def: u64,
        n_in: u8,
        sig: [2 * max_inputs]u8,
        pipeline: metal.Pipeline,
    };

    pub fn addOutput(c: *Config, shape: []const c_int, dtype: Dtype) core.Error!void {
        c.last = null;
        if (c.n_out == max_outputs or shape.len > core.max_dims) return error.TensorShape;
        @memcpy(c.out_shapes[c.n_out][0..shape.len], shape);
        c.out_ndims[c.n_out] = @intCast(shape.len);
        c.out_dtypes[c.n_out] = dtype;
        c.n_out += 1;
    }

    pub fn addTemplate(c: *Config, name: []const u8, value: TemplateValue) core.Error!void {
        c.last = null;
        if (c.n_targs == max_template_args or name.len > 48) return error.TensorShape;
        var arg: TemplateArg = .{ .value = value, .name_len = @intCast(name.len) };
        @memcpy(arg.name[0..name.len], name);
        c.targs[c.n_targs] = arg;
        c.n_targs += 1;
    }
};

pub const recent_slots = 16;
/// A launch with more template arguments than a `Recent` holds takes the key every time.
pub const recent_targs = 16;

/// One instantiation as a launch states it, and its pipeline.
const Recent = struct {
    n_targs: u8,
    targs: [recent_targs]TemplateArg,
    n_out: u8,
    out_dtypes: [max_outputs]Dtype,
    n_in: u8,
    /// Per input: its dtype and how it is passed.
    sig: [2 * max_inputs]u8,
    pipeline: metal.Pipeline,

    fn answers(r: *const Recent, inputs: []const *Tensor, cfg: *const Config) bool {
        if (r.n_targs != cfg.n_targs or r.n_out != cfg.n_out or r.n_in != inputs.len) return false;
        for (r.targs[0..r.n_targs], cfg.targs[0..cfg.n_targs]) |a, b| {
            if (a.name_len != b.name_len or !std.mem.eql(u8, a.name[0..a.name_len], b.name[0..b.name_len]) or !std.meta.eql(a.value, b.value)) return false;
        }
        if (!std.mem.eql(Dtype, r.out_dtypes[0..r.n_out], cfg.out_dtypes[0..cfg.n_out])) return false;
        return sigMatches(&r.sig, inputs);
    }

    fn of(inputs: []const *Tensor, cfg: *const Config, pipeline: metal.Pipeline) Recent {
        var r: Recent = .{ .n_targs = @intCast(cfg.n_targs), .targs = undefined, .n_out = @intCast(cfg.n_out), .out_dtypes = undefined, .n_in = @intCast(inputs.len), .sig = undefined, .pipeline = pipeline };
        @memcpy(r.targs[0..cfg.n_targs], cfg.targs[0..cfg.n_targs]);
        @memcpy(r.out_dtypes[0..cfg.n_out], cfg.out_dtypes[0..cfg.n_out]);
        fillSig(&r.sig, inputs);
        return r;
    }
};

var next_def: u64 = 1;

/// A kernel as its maker gave it.
pub const Def = struct {
    /// Never reused, so a config's `last` cannot answer for a kernel made at a freed one's address.
    id: u64,
    name: []u8,
    inputs: [][]u8,
    outputs: [][]u8,
    source: []u8,
    header: []u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
    /// Per input: whether the source reads its `_shape`, `_strides`, `_ndim`, each one more buffer.
    shape_infos: [][3]bool,
    /// True when at least one entry in `shape_infos` is true; false lets `bindAndDispatch` skip per-input descriptor checks.
    has_shape_infos: bool = false,
    instances: std.StringHashMapUnmanaged(metal.Pipeline) = .empty,
    /// The instantiations launched last, compared field by field: a launch that finds its own skips the key.
    recent: [recent_slots]Recent = undefined,
    recent_count: u8 = 0,
    recent_next: u8 = 0,

    pub fn create(name: []const u8, inputs: []const []const u8, outputs: []const []const u8, source: []const u8, header: []const u8, ensure_row_contiguous: bool, atomic_outputs: bool) !*Def {
        const d = try gpa.create(Def);
        errdefer gpa.destroy(d);
        const dup_name = try gpa.dupe(u8, name);
        errdefer gpa.free(dup_name);
        const dup_inputs = try gpa.alloc([]u8, inputs.len);
        errdefer gpa.free(dup_inputs);
        const dup_outputs = try gpa.alloc([]u8, outputs.len);
        errdefer gpa.free(dup_outputs);
        const dup_source: []u8 = if (source.len > 0) try gpa.dupe(u8, source) else &.{};
        errdefer if (dup_source.len > 0) gpa.free(dup_source);
        const dup_header: []u8 = if (header.len > 0) try gpa.dupe(u8, header) else &.{};
        errdefer if (dup_header.len > 0) gpa.free(dup_header);
        const shape_infos = try gpa.alloc([3]bool, inputs.len);
        errdefer gpa.free(shape_infos);
        const stripped: ?[]u8 = if (source.len > 0) try custom.stripComments(gpa, source) else null;
        defer if (stripped) |s| gpa.free(s);
        var in_done: usize = 0;
        var has_shape_infos = false;
        errdefer for (dup_inputs[0..in_done]) |s| gpa.free(s);
        for (inputs, 0..) |n, i| {
            dup_inputs[i] = try gpa.dupe(u8, n);
            in_done += 1;
            if (stripped) |st| {
                inline for (.{ "_shape", "_strides", "_ndim" }, 0..) |suffix, k| {
                    const needle = try std.mem.concat(gpa, u8, &.{ n, suffix });
                    defer gpa.free(needle);
                    const found = std.mem.indexOf(u8, st, needle) != null;
                    shape_infos[i][k] = found;
                    if (found) has_shape_infos = true;
                }
            } else {
                shape_infos[i] = .{ false, false, false };
            }
        }
        var out_done: usize = 0;
        errdefer for (dup_outputs[0..out_done]) |s| gpa.free(s);
        for (outputs, 0..) |n, i| {
            dup_outputs[i] = try gpa.dupe(u8, n);
            out_done += 1;
        }
        d.* = .{
            .id = next_def,
            .name = dup_name,
            .inputs = dup_inputs,
            .outputs = dup_outputs,
            .source = dup_source,
            .header = dup_header,
            .ensure_row_contiguous = ensure_row_contiguous,
            .atomic_outputs = atomic_outputs,
            .shape_infos = shape_infos,
            .has_shape_infos = has_shape_infos,
        };
        next_def += 1;
        _ = live_defs.fetchAdd(1, .monotonic);
        return d;
    }

    /// Lightweight `Def` for a precompiled `sushi.metallib` kernel: skips duplicating unused MSL
    /// `source`/`header` strings and skips comment-stripping scans by taking `shape_infos` directly.
    pub fn createPrecompiled(name: []const u8, inputs: []const []const u8, outputs: []const []const u8, shape_infos: []const [3]bool, ensure_row_contiguous: bool) !*Def {
        if (shape_infos.len != 0 and shape_infos.len != inputs.len) return error.TensorShape;
        const d = try create(name, inputs, outputs, "", "", ensure_row_contiguous, false);
        if (shape_infos.len == inputs.len) {
            @memcpy(d.shape_infos, shape_infos);
            for (shape_infos) |si| {
                if (si[0] or si[1] or si[2]) {
                    d.has_shape_infos = true;
                    break;
                }
            }
        }
        return d;
    }

    /// Frees a `Def` and its owned metadata (pipelines in `instances` are borrowed from `stock`).
    pub fn destroy(d: *Def) void {
        var it = d.instances.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        d.instances.deinit(gpa);
        for (d.inputs) |s| gpa.free(s);
        gpa.free(d.inputs);
        for (d.outputs) |s| gpa.free(s);
        gpa.free(d.outputs);
        gpa.free(d.name);
        if (d.source.len > 0) gpa.free(d.source);
        if (d.header.len > 0) gpa.free(d.header);
        gpa.free(d.shape_infos);
        gpa.destroy(d);
        _ = live_defs.fetchSub(1, .monotonic);
    }
};

/// Count of live `Def` allocations (incremented in `Def.create`, decremented in `Def.destroy`).
pub var live_defs: std.atomic.Value(usize) = .init(0);

/// How an input reaches the kernel: a 0-d one by reference, any other as a device pointer. MLX also puts an array
/// under 8 elements in the constant address space, a second pipeline for the same source that a request would
/// compile the first time an input came short; the engine has one.
fn passing(t: *const Tensor) u8 {
    return if (t.ndim == 0) 's' else 'd';
}

threadlocal var key_buf: std.ArrayList(u8) = .empty;

/// Instance keys built since the process began.
pub var key_builds: u64 = 0;

/// A launch's pipeline. A dry recording looks none up and caches none (`core.dry_pipeline`), unless it is making its
/// pipelines (`core.dry_makes`): then the pipeline is made as here, and the dispatch still takes the dry one.
fn launchPipeline(def: *Def, bound: []const *Tensor, cfg: *Config) LaunchError!metal.Pipeline {
    if (core.dryNoPipeline()) return core.dry_pipeline;
    const made = pipelineOf(def, bound, cfg) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => |other| @as(LaunchError, @errorCast(other)),
    };
    return if (core.dryOn()) core.dry_pipeline else made;
}

/// The pipeline of `def` at these inputs and this config, fetched once from `sushi.metallib`.
fn pipelineOf(def: *Def, inputs: []const *Tensor, cfg: *Config) !metal.Pipeline {
    if (stock.noting != null) return instanceOf(def, inputs, cfg);
    if (cfg.last) |*l| if (l.def == def.id and l.n_in == inputs.len and sigMatches(&l.sig, inputs)) return l.pipeline;
    const pipeline = try pipelineByValue(def, inputs, cfg);
    var last: Config.Last = .{ .def = def.id, .n_in = @intCast(inputs.len), .sig = undefined, .pipeline = pipeline };
    fillSig(&last.sig, inputs);
    cfg.last = last;
    return pipeline;
}

fn sigMatches(sig: *const [2 * max_inputs]u8, inputs: []const *Tensor) bool {
    for (inputs, 0..) |in, i| {
        if (sig[2 * i] != @as(u8, @intCast(@backingInt(in.dtype))) or sig[2 * i + 1] != passing(in)) return false;
    }
    return true;
}

fn fillSig(sig: *[2 * max_inputs]u8, inputs: []const *Tensor) void {
    for (inputs, 0..) |in, i| {
        sig[2 * i] = @intCast(@backingInt(in.dtype));
        sig[2 * i + 1] = passing(in);
    }
}

/// `def`'s pipeline for a launch that no config remembers: one of the instantiations it launched last, else by key.
fn pipelineByValue(def: *Def, inputs: []const *Tensor, cfg: *const Config) !metal.Pipeline {
    for (def.recent[0..def.recent_count]) |*r| if (r.answers(inputs, cfg)) return r.pipeline;
    const pipeline = try instanceOf(def, inputs, cfg);
    if (cfg.n_targs <= recent_targs) {
        const slot = def.recent_next;
        def.recent[slot] = Recent.of(inputs, cfg, pipeline);
        def.recent_count = @max(def.recent_count, slot + 1);
        def.recent_next = (slot + 1) % recent_slots;
    }
    return pipeline;
}

fn appendInstanceKey(w: *std.ArrayList(u8), a: ?std.mem.Allocator, inputs: []const *Tensor, cfg: *const Config) !void {
    for (cfg.targs[0..cfg.n_targs]) |arg| {
        if (a) |alloc| {
            try w.appendSlice(alloc, arg.name[0..arg.name_len]);
            try w.append(alloc, 0);
            switch (arg.value) {
                .int => |v| try w.print(alloc, "i{d}", .{v}),
                .boolean => |v| try w.print(alloc, "b{d}", .{@intFromBool(v)}),
                .dtype => |d| try w.print(alloc, "t{d}", .{@backingInt(d)}),
            }
            try w.append(alloc, 0);
        } else {
            try w.appendSliceBounded(arg.name[0..arg.name_len]);
            try w.appendBounded(0);
            var num_buf: [32]u8 = undefined;
            const val_s = switch (arg.value) {
                .int => |v| std.fmt.bufPrint(&num_buf, "i{d}", .{v}) catch return error.OutOfMemory,
                .boolean => |v| std.fmt.bufPrint(&num_buf, "b{d}", .{@intFromBool(v)}) catch return error.OutOfMemory,
                .dtype => |d| std.fmt.bufPrint(&num_buf, "t{d}", .{@backingInt(d)}) catch return error.OutOfMemory,
            };
            try w.appendSliceBounded(val_s);
            try w.appendBounded(0);
        }
    }
    if (a) |alloc| {
        try w.append(alloc, 1);
        for (inputs) |in| {
            try w.append(alloc, @intCast(@backingInt(in.dtype)));
            try w.append(alloc, passing(in));
        }
        for (cfg.out_dtypes[0..cfg.n_out]) |d| try w.append(alloc, @intCast(@backingInt(d)));
    } else {
        try w.appendBounded(1);
        for (inputs) |in| {
            try w.appendBounded(@intCast(@backingInt(in.dtype)));
            try w.appendBounded(passing(in));
        }
        for (cfg.out_dtypes[0..cfg.n_out]) |d| try w.appendBounded(@intCast(@backingInt(d)));
    }
}

/// Strictly read-only, zero-alloc resolution of `(def, inputs, cfg)` against the precompiled
/// metallib catalog (never mutates error state or compiles).
fn resolveForPeek(def: *const Def, inputs: []const *Tensor, cfg: *const Config, resolved: *custom.Resolved) bool {
    if (def.atomic_outputs) return false;
    if (inputs.len != def.inputs.len or cfg.n_out != def.outputs.len) return false;
    if (inputs.len > max_inputs or cfg.n_out > max_outputs or cfg.n_targs > max_template_args) return false;
    var rt_in: [max_inputs]custom.RuntimeInput = undefined;
    for (inputs, 0..) |in, i| {
        rt_in[i] = .{
            .name = def.inputs[i],
            .dtype = custom.Dtype.fromInt(@backingInt(in.dtype)) orelse return false,
            .scalar = in.ndim == 0,
        };
    }
    var rt_out: [max_outputs]custom.Dtype = undefined;
    for (cfg.out_dtypes[0..cfg.n_out], 0..) |d, i| {
        rt_out[i] = custom.Dtype.fromInt(@backingInt(d)) orelse return false;
    }
    var rt_targs: [max_template_args]custom.RuntimeTarg = undefined;
    for (cfg.targs[0..cfg.n_targs], 0..) |*arg, i| {
        rt_targs[i] = .{
            .name = arg.name[0..arg.name_len],
            .value = switch (arg.value) {
                .int => |v| .{ .int = v },
                .boolean => |v| .{ .boolean = v },
                .dtype => |d| .{ .dtype = custom.Dtype.fromInt(@backingInt(d)) orelse return false },
            },
        };
    }
    return resolve_abi.resolve(def.name, rt_in[0..inputs.len], rt_out[0..cfg.n_out], rt_targs[0..cfg.n_targs], resolved);
}

/// Read-only probe of already-compiled or manifest-preloaded pipelines (`cfg.last`, `def.recent`,
/// `def.instances`, and `stock.peekCached`) with zero heap allocation and zero Metal compilation,
/// so `dryNoPipeline()` recordings after warmup or manifest reload observe the exact GPU
/// `max_threads` grant used during live replay.
fn cachedPipeline(def: *const Def, inputs: []const *Tensor, cfg: *const Config) ?metal.Pipeline {
    if (stock.isNoting()) return null;
    if (cfg.last) |*l| if (l.def == def.id and l.n_in == inputs.len and sigMatches(&l.sig, inputs)) return l.pipeline;
    for (def.recent[0..def.recent_count]) |*r| if (r.answers(inputs, cfg)) return r.pipeline;
    if (def.instances.count() > 0) {
        var stack_buf: [1024]u8 = undefined;
        var w: std.ArrayList(u8) = .initBuffer(&stack_buf);
        if (appendInstanceKey(&w, null, inputs, cfg)) |_| {
            if (def.instances.get(w.items)) |p| return p;
        } else |_| {}
    }
    var resolved: custom.Resolved = .{};
    if (!resolveForPeek(def, inputs, cfg, &resolved)) return null;
    const key = if (resolved.n_flags == 0 and resolved.n_ints == 0) resolved.fnName() else resolved.hashKey();
    return stock.peekCached(key);
}

fn instanceOf(def: *Def, inputs: []const *Tensor, cfg: *const Config) !metal.Pipeline {
    key_builds += 1;
    key_buf.clearRetainingCapacity();
    try appendInstanceKey(&key_buf, gpa, inputs, cfg);
    if (stock.noting == null) {
        if (def.instances.get(key_buf.items)) |p| return p;
    }

    if (def.atomic_outputs) {
        var msg: [256]u8 = undefined;
        metal.setError(std.fmt.bufPrint(&msg, "atomic custom kernel not in sushi.metallib: {s}", .{def.name}) catch def.name);
        log.err("[engine] atomic custom kernel not supported in sushi.metallib: {s}\n", .{def.name});
        return error.MetalCompile;
    }

    var rt_in: [max_inputs]custom.RuntimeInput = undefined;
    for (inputs, 0..) |in, i| {
        rt_in[i] = .{
            .name = def.inputs[i],
            .dtype = custom.Dtype.fromInt(@backingInt(in.dtype)) orelse return core.refusing("a custom kernel input dtype not supported on Cooler", error.TensorDtype),
            .scalar = in.ndim == 0,
        };
    }
    var rt_out: [max_outputs]custom.Dtype = undefined;
    for (cfg.out_dtypes[0..cfg.n_out], 0..) |d, i| {
        rt_out[i] = custom.Dtype.fromInt(@backingInt(d)) orelse return core.refusing("a custom kernel output dtype not supported on Cooler", error.TensorDtype);
    }
    var rt_targs: [max_template_args]custom.RuntimeTarg = undefined;
    for (cfg.targs[0..cfg.n_targs], 0..) |*arg, i| {
        rt_targs[i] = .{
            .name = arg.name[0..arg.name_len],
            .value = switch (arg.value) {
                .int => |v| .{ .int = v },
                .boolean => |v| .{ .boolean = v },
                .dtype => |d| .{ .dtype = custom.Dtype.fromInt(@backingInt(d)) orelse return core.refusing("a custom kernel template dtype not supported on Cooler", error.TensorDtype) },
            },
        };
    }

    var resolved: custom.Resolved = .{};
    if (!resolve_abi.resolve(def.name, rt_in[0..inputs.len], rt_out[0..cfg.n_out], rt_targs[0..cfg.n_targs], &resolved)) {
        var msg: [512]u8 = undefined;
        var w: std.ArrayList(u8) = .initBuffer(&msg);
        w.appendSliceBounded(def.name) catch {};
        w.appendSliceBounded(" not in sushi.metallib (in:") catch {};
        for (rt_in[0..inputs.len], 0..) |ri, idx| {
            if (idx > 0) w.appendBounded(',') catch {};
            w.appendSliceBounded(ri.dtype.shortName()) catch {};
        }
        w.appendSliceBounded(" out:") catch {};
        for (rt_out[0..cfg.n_out], 0..) |od, idx| {
            if (idx > 0) w.appendBounded(',') catch {};
            w.appendSliceBounded(od.shortName()) catch {};
        }
        w.appendBounded(')') catch {};
        metal.setError(w.items);
        log.err("[engine] kernel not in sushi.metallib: {s}\n", .{w.items});
        return error.MetalCompile;
    }

    // Kept below (`def.instances`, `def.recent`, a config's last): the pipeline itself, in a dry pass too.
    const pipeline = if (resolved.n_flags == 0 and resolved.n_ints == 0)
        try stock.kernelMade(resolved.fnName())
    else blk: {
        var flags: [custom.max_fc_bools]metal.Flag = undefined;
        for (resolved.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
        var ints_fc: [custom.max_fc_ints]metal.IntConstant = undefined;
        for (resolved.intSlice(), 0..) |c, i| ints_fc[i] = .{ .index = c.index, .value = c.value };
        break :blk try stock.kernelConstantsMade(resolved.fnName(), resolved.hashKey(), flags[0..resolved.n_flags], ints_fc[0..resolved.n_ints]);
    };

    if (stock.noting == null) {
        try def.instances.ensureUnusedCapacity(gpa, 1);
        def.instances.putAssumeCapacity(try gpa.dupe(u8, key_buf.items), pipeline);
    }
    return pipeline;
}

pub const LaunchError = core.Error || error{ThreadGroupTooLarge};

/// A test's grant: a kernel whose name starts with `grant_cap_name` (any, when empty) is given at most `grant_cap`
/// threads a group, as a GPU that grants it less than it asks would.
pub var grant_cap: usize = std.math.maxInt(usize);
pub var grant_cap_name: []const u8 = "";

pub const TestPtrs = struct {
    grant_cap: *usize,
    grant_cap_name: *[]const u8,
    refused_threads: *usize,
};

pub fn testPtrs() TestPtrs {
    comptime std.debug.assert(build_options.test_seams);
    if (comptime @import("../unit_split.zig").call_cooler_extern) {
        const uc = @import("../unit_call.zig");
        const Fn = @TypeOf(testPtrs);
        return uc.callTyped("sushi_cooler_test_kernel_ptrs_" ++ uc.abiSigHex(Fn), Fn, .{});
    }
    return .{ .grant_cap = &grant_cap, .grant_cap_name = &grant_cap_name, .refused_threads = &refused_threads };
}

/// The threadgroup limit of the pipeline a launch refused for.
pub var refused_limit: usize = 0;
pub var refused_threads: usize = 0;

/// Runs `def` on `inputs` into fresh tensors written to `outputs` (one per output of `cfg`), which the caller owns.
pub fn launch(def: *Def, inputs: []const *Tensor, cfg: *Config, outputs: []*Tensor) LaunchError!void {
    return launchWith(def, inputs, cfg, outputs, .fresh);
}

/// `launch`, its one output written over `into` (row-contiguous, of the output's shape and dtype): the elements the
/// kernel does not write keep what `into` holds. `outputs[0]` shares its bytes. The caller promises the kernel writes
/// none of the elements a pending write to `into` does, so it runs beside them (`core.bindOutDisjoint`).
pub fn launchInto(def: *Def, inputs: []const *Tensor, cfg: *Config, outputs: []*Tensor, into: ?*Tensor) LaunchError!void {
    return launchWith(def, inputs, cfg, outputs, if (into) |t| .{ .into = t } else .fresh);
}

/// `launchInto` of a fresh output the later launches write into: bound as theirs are, it runs beside them.
pub fn launchDisjoint(def: *Def, inputs: []const *Tensor, cfg: *Config, outputs: []*Tensor) LaunchError!void {
    return launchWith(def, inputs, cfg, outputs, .disjoint);
}

/// Total Metal buffer slots a launch binds across `inputs` (plus shape/strides/ndim descriptors) and `n_out` outputs.
pub fn bindingSlots(def: *const Def, inputs: []const *Tensor, n_out: usize) usize {
    if (!def.has_shape_infos) return inputs.len + n_out;
    return bindingSlotsFor(def.shape_infos, inputs, n_out);
}

fn bindingSlotsFor(shape_infos: []const [3]bool, inputs: []const *Tensor, n_out: usize) usize {
    var total: usize = n_out;
    for (inputs, 0..) |in, i| {
        total += 1;
        if (in.ndim == 0 or i >= shape_infos.len) continue;
        for (shape_infos[i]) |want| {
            if (want) total += 1;
        }
    }
    return total;
}

/// Output tensor descriptor for `launchPrecompiled`.
pub const OutSpec = struct {
    shape: []const c_int,
    dtype: Dtype,
};

const ConstSeal = opaque {};
const const_seal: *const ConstSeal = @ptrFromInt(0x5355_5348_495F_4350); // "SUSHI_CP"

/// D97-safe inline constant parameter payload for `LaunchOpts.const_params` (zero heap allocation,
/// zero FC slots, unforgeable opaque seal requiring construction via `ConstParams.of` / `ofAt`
/// which comptime-enforces `metal.abi.isAllowedConstantType` and `metal.abi.validateStruct`).
pub const ConstParams = struct {
    pub const max_bytes: usize = 512;

    _const_seal: *const ConstSeal,
    buf: [max_bytes]u8 = undefined,
    len: u16,
    /// Explicit Metal buffer index, or `null` to bind sequentially right after the last output tensor.
    slot: ?u8,

    /// Packs `value` into an inline constant buffer bound sequentially after all tensor/shape slots.
    pub fn of(value: anytype) ConstParams {
        return ofAt(value, null);
    }

    /// Packs `value` into an inline constant buffer bound at `slot` (or sequential when `slot == null`).
    pub fn ofAt(value: anytype, slot: ?u8) ConstParams {
        const T = @TypeOf(value);
        comptime {
            if (!metal.abi.isAllowedConstantType(T)) {
                @compileError(metal.abi.constantTypeError(T) orelse "kernel.ConstParams: disallowed constant buffer type");
            }
            if (@sizeOf(T) > max_bytes) {
                @compileError(std.fmt.comptimePrint(
                    "kernel.ConstParams: `{s}` size {d} exceeds ConstParams.max_bytes ({d})",
                    .{ @typeName(T), @sizeOf(T), max_bytes },
                ));
            }
            if (@typeInfo(T) == .@"struct") {
                metal.abi.validateStruct(T);
            }
        }
        var cp: ConstParams = .{
            ._const_seal = const_seal,
            .len = @intCast(@sizeOf(T)),
            .slot = slot,
        };
        const v = value;
        @memcpy(cp.buf[0..@sizeOf(T)], std.mem.asBytes(&v));
        return cp;
    }

    pub fn isValid(self: *const ConstParams) bool {
        return self._const_seal == const_seal and self.len > 0 and self.len <= max_bytes;
    }

    pub fn slice(self: *const ConstParams) []const u8 {
        std.debug.assert(self.isValid());
        return self.buf[0..self.len];
    }
};

/// Validates constant-param slot placement against `tensor_slots` (inputs + shape descriptors + outputs)
/// and returns total high-water buffer slots (must stay `<= metal.max_buffer_slots`).
pub fn bindingSlotsWithConst(tensor_slots: usize, const_params: ?ConstParams) LaunchError!usize {
    const cp = const_params orelse {
        if (tensor_slots > metal.max_buffer_slots)
            return core.refusing("a kernel launch binds more buffer slots than Metal allows", error.TensorUnsupported);
        return tensor_slots;
    };
    if (!cp.isValid()) return error.TensorShape;
    const cp_slot: usize = if (cp.slot) |s| blk: {
        if (s < tensor_slots)
            return core.refusing("LaunchOpts.const_params slot collides with a bound tensor/shape slot", error.TensorUnsupported);
        break :blk s;
    } else tensor_slots;
    const total = cp_slot + 1;
    if (total > metal.max_buffer_slots)
        return core.refusing("a kernel launch binds more buffer slots than Metal allows", error.TensorUnsupported);
    return total;
}

/// Direct precompiled `sushi.metallib` kernel launch descriptor: resolves straight to `stock` with typed
/// function constants, bypassing `Def` allocation, MSL string duplication, and string-name reverse parsing.
pub const Precompiled = struct {
    fn_name: []const u8,
    /// Optional pre-formatted hash key for `stock.kernelConstantsMade`; formatted on the stack if empty.
    hash_key: []const u8 = "",
    flags: []const metal.Flag = &.{},
    ints: []const metal.IntConstant = &.{},
    /// Optional per-input `{ _shape, _strides, _ndim }` flags (empty means none).
    shape_infos: []const [3]bool = &.{},
    ensure_row_contiguous: bool = true,

    /// Builds a `Precompiled` descriptor directly from a `custom.Resolved` value using caller-owned FC buffers.
    pub fn fromResolved(
        resolved: *const custom.Resolved,
        flags_buf: *[custom.max_fc_bools]metal.Flag,
        ints_buf: *[custom.max_fc_ints]metal.IntConstant,
        ensure_row_contiguous: bool,
    ) Precompiled {
        for (resolved.flagSlice(), 0..) |f, i| flags_buf[i] = .{ .index = f.index, .value = f.value };
        for (resolved.intSlice(), 0..) |c, i| ints_buf[i] = .{ .index = c.index, .value = c.value };
        return .{
            .fn_name = resolved.fnName(),
            .hash_key = resolved.hashKey(),
            .flags = flags_buf[0..resolved.n_flags],
            .ints = ints_buf[0..resolved.n_ints],
            .ensure_row_contiguous = ensure_row_contiguous,
        };
    }
};

/// Launch geometry and output descriptors for `launchPrecompiled*`.
pub const LaunchOpts = struct {
    grid: [3]c_int,
    group: [3]c_int,
    outs: []const OutSpec = &.{},
    /// Optional D97-safe inline constant struct bound via `Pass.bytes` (zero arena alloc, zero FCs).
    const_params: ?ConstParams = null,
};

pub fn canonicalizeFcs(
    flags: []const metal.Flag,
    ints_fc: []const metal.IntConstant,
    flags_out: *[custom.max_fc_bools]metal.Flag,
    ints_out: *[custom.max_fc_ints]metal.IntConstant,
) LaunchError!struct { flags: []const metal.Flag, ints: []const metal.IntConstant } {
    if (flags.len > custom.max_fc_bools or ints_fc.len > custom.max_fc_ints) return error.TensorShape;
    @memcpy(flags_out[0..flags.len], flags);
    @memcpy(ints_out[0..ints_fc.len], ints_fc);
    const f_slice = flags_out[0..flags.len];
    const i_slice = ints_out[0..ints_fc.len];
    if (f_slice.len > 1) {
        std.mem.sortUnstable(metal.Flag, f_slice, {}, struct {
            fn lt(_: void, a: metal.Flag, b: metal.Flag) bool {
                return a.index < b.index;
            }
        }.lt);
        for (1..f_slice.len) |i| if (f_slice[i].index == f_slice[i - 1].index) return error.TensorShape;
    }
    if (i_slice.len > 1) {
        std.mem.sortUnstable(metal.IntConstant, i_slice, {}, struct {
            fn lt(_: void, a: metal.IntConstant, b: metal.IntConstant) bool {
                return a.index < b.index;
            }
        }.lt);
        for (1..i_slice.len) |i| if (i_slice[i].index == i_slice[i - 1].index) return error.TensorShape;
    }
    // Metal `MTLFunctionConstantValues` shares one index namespace across bool and int constants.
    var fi: usize = 0;
    var ii: usize = 0;
    while (fi < f_slice.len and ii < i_slice.len) {
        if (f_slice[fi].index == i_slice[ii].index) return error.TensorShape;
        if (f_slice[fi].index < i_slice[ii].index) fi += 1 else ii += 1;
    }
    return .{ .flags = f_slice, .ints = i_slice };
}

/// Fetches the precompiled Metal pipeline for `spec`, honoring dry recording (`core.dryNoPipeline` / `core.dryOn`).
pub fn precompiledPipeline(spec: Precompiled) LaunchError!metal.Pipeline {
    if (core.dryNoPipeline()) return core.dry_pipeline;
    const made = blk: {
        if (spec.flags.len == 0 and spec.ints.len == 0) {
            break :blk try stock.kernelMade(spec.fn_name);
        }
        var flags_sorted: [custom.max_fc_bools]metal.Flag = undefined;
        var ints_sorted: [custom.max_fc_ints]metal.IntConstant = undefined;
        const canon = try canonicalizeFcs(spec.flags, spec.ints, &flags_sorted, &ints_sorted);
        var key_storage: [1024]u8 = undefined;
        const hash_key = if (spec.hash_key.len > 0)
            spec.hash_key
        else
            formatPrecompiledHashKey(&key_storage, spec.fn_name, canon.flags, canon.ints) catch return error.OutOfMemory;
        break :blk try stock.kernelConstantsMade(spec.fn_name, hash_key, canon.flags, canon.ints);
    };
    return if (core.dryOn()) core.dry_pipeline else made;
}

fn validateLaunchDims(grid: [3]c_int, group: [3]c_int) LaunchError!void {
    inline for (0..3) |i| {
        if (grid[i] <= 0 or group[i] <= 0) return error.TensorShape;
    }
}

pub fn formatPrecompiledHashKey(buf: []u8, fn_name: []const u8, flags: []const metal.Flag, ints_fc: []const metal.IntConstant) error{OutOfMemory}![]const u8 {
    var w: std.ArrayList(u8) = .initBuffer(buf);
    try w.appendSliceBounded(fn_name);
    if (flags.len > 0 or ints_fc.len > 0) {
        try w.appendBounded('|');
        var first = true;
        for (flags) |f| {
            if (!first) try w.appendBounded(',');
            first = false;
            var tmp: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&tmp, "b{d}={d}", .{ f.index, @intFromBool(f.value) }) catch return error.OutOfMemory;
            try w.appendSliceBounded(s);
        }
        for (ints_fc) |c| {
            if (!first) try w.appendBounded(',');
            first = false;
            var tmp: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&tmp, "i{d}={d}", .{ c.index, c.value }) catch return error.OutOfMemory;
            try w.appendSliceBounded(s);
        }
    }
    return w.items;
}

/// Direct typed launch of a precompiled `sushi.metallib` function into fresh outputs (zero `Def`, zero `key_builds`).
pub fn launchPrecompiled(spec: Precompiled, inputs: []const *Tensor, opts: LaunchOpts, outputs: []*Tensor) LaunchError!void {
    return launchPrecompiledWith(spec, inputs, opts, outputs, .fresh);
}

/// `launchPrecompiled` writing output 0 over `into` (disjoint when `into == null`).
pub fn launchPrecompiledInto(spec: Precompiled, inputs: []const *Tensor, opts: LaunchOpts, outputs: []*Tensor, into: ?*Tensor) LaunchError!void {
    return launchPrecompiledWith(spec, inputs, opts, outputs, if (into) |t| .{ .into = t } else .disjoint);
}

/// `launchPrecompiled` binding fresh outputs as disjoint for subsequent `launchPrecompiledInto` calls.
pub fn launchPrecompiledDisjoint(spec: Precompiled, inputs: []const *Tensor, opts: LaunchOpts, outputs: []*Tensor) LaunchError!void {
    return launchPrecompiledWith(spec, inputs, opts, outputs, .disjoint);
}

/// `launchPrecompiled` whose last output is the engine's counter page.
pub fn launchPrecompiledCounted(spec: Precompiled, inputs: []const *Tensor, opts: LaunchOpts, outputs: []*Tensor) LaunchError!void {
    return launchPrecompiledWith(spec, inputs, opts, outputs, .counted);
}

/// Direct typed in-place launch of a precompiled `sushi.metallib` function into caller-owned `dsts`.
pub fn launchPrecompiledInPlace(spec: Precompiled, inputs: []const *Tensor, grid: [3]c_int, group: [3]c_int, dsts: []*Tensor) LaunchError!void {
    return launchPrecompiledInPlaceWithConst(spec, inputs, grid, group, dsts, null);
}

/// Direct typed in-place launch of a precompiled `sushi.metallib` function into caller-owned `dsts`
/// with an optional D97-safe inline `ConstParams` buffer.
pub fn launchPrecompiledInPlaceWithConst(spec: Precompiled, inputs: []const *Tensor, grid: [3]c_int, group: [3]c_int, dsts: []*Tensor, const_params: ?ConstParams) LaunchError!void {
    if (inputs.len > max_inputs or dsts.len > max_outputs) return error.TensorShape;
    if (spec.shape_infos.len != 0 and spec.shape_infos.len != inputs.len) return error.TensorShape;
    try validateLaunchDims(grid, group);
    _ = try bindingSlotsWithConst(bindingSlotsFor(spec.shape_infos, inputs, dsts.len), const_params);

    var bound: [max_inputs]*Tensor = undefined;
    var copied: [max_inputs]bool = @splat(false);
    var n_bound: usize = 0;
    defer for (bound[0..n_bound], copied[0..n_bound]) |t, c| {
        if (c) core.release(t);
    };
    try bindInputs(inputs, spec.ensure_row_contiguous, &bound, &copied, &n_bound);

    const pipeline = try precompiledPipeline(spec);
    try checkThreadGroup(spec.fn_name, pipeline, group);

    for (dsts) |dst| {
        if (dst.pending != null) try ops.settle(dst);
        const in_place = !dst.repeats() and dst.rowContiguous() and try core.sole(dst.store);
        if (!in_place) {
            if (core.arenaActive() and dst.store.origin != .arena) {
                return core.refusing("in-place precompiled kernel launch onto a non-sole or non-contiguous persistent store during an active arena execution", error.PlanEscape);
            }
            core.adopt(dst, try ops.contiguousCopy(dst));
        }
        core.countUpdate(in_place);
    }

    try bindAndDispatch(pipeline, bound[0..n_bound], spec.shape_infos, dsts, .fresh, grid, group, if (const_params) |*cp| cp else null);
}

fn launchPrecompiledWith(spec: Precompiled, inputs: []const *Tensor, opts: LaunchOpts, outputs: []*Tensor, how: Outputs) LaunchError!void {
    if (core.intoArmed()) |dst| for (inputs) |in| if (in.store == dst) return core.refusing("a launch whose output `into` names reads it too", error.TensorUnsupported);
    if (inputs.len > max_inputs or opts.outs.len > max_outputs or outputs.len != opts.outs.len) return error.TensorShape;
    if ((how == .into or how == .counted) and opts.outs.len == 0) return error.TensorShape;
    if (spec.shape_infos.len != 0 and spec.shape_infos.len != inputs.len) return error.TensorShape;
    try validateLaunchDims(opts.grid, opts.group);
    _ = try bindingSlotsWithConst(bindingSlotsFor(spec.shape_infos, inputs, opts.outs.len), opts.const_params);

    var bound: [max_inputs]*Tensor = undefined;
    var copied: [max_inputs]bool = @splat(false);
    var n_bound: usize = 0;
    defer for (bound[0..n_bound], copied[0..n_bound]) |t, c| {
        if (c) core.release(t);
    };
    try bindInputs(inputs, spec.ensure_row_contiguous, &bound, &copied, &n_bound);

    const pipeline = try precompiledPipeline(spec);
    try checkThreadGroup(spec.fn_name, pipeline, opts.group);

    var made: usize = 0;
    errdefer for (outputs[0..made]) |t| core.release(t);
    for (opts.outs, 0..) |os, i| {
        if (os.shape.len > core.max_dims) return error.TensorShape;
        outputs[i] = if (how == .into and i == 0) blk: {
            const t = how.into;
            if (t.dtype != os.dtype or t.ndim != os.shape.len or !t.rowContiguous()) return error.TensorShape;
            for (t.shape[0..t.ndim], os.shape) |a, b| if (a != b) return error.TensorShape;
            break :blk try core.share(t);
        } else if (how == .counted and i + 1 == opts.outs.len) blk: {
            if (os.dtype != .uint32 or os.shape.len != 1 or os.shape[0] != core.counter_page_words) return error.TensorShape;
            break :blk try core.counterPage();
        } else try core.freshOut(os.dtype, os.shape);
        made += 1;
    }

    try bindAndDispatch(pipeline, bound[0..n_bound], spec.shape_infos, outputs, how, opts.grid, opts.group, if (opts.const_params) |*cp| cp else null);
}

fn bindInputs(inputs: []const *Tensor, ensure_row_contiguous: bool, bound: *[max_inputs]*Tensor, copied: *[max_inputs]bool, n_bound: *usize) LaunchError!void {
    for (inputs) |in| {
        if (ensure_row_contiguous and !in.rowContiguous()) {
            bound[n_bound.*] = try ops.contiguousCopy(in);
            copied[n_bound.*] = true;
        } else bound[n_bound.*] = in;
        n_bound.* += 1;
    }
}

fn grantedThreads(name: []const u8, pipeline: metal.Pipeline) usize {
    return if (comptime build_options.test_seams)
        (if (std.mem.startsWith(u8, name, grant_cap_name)) @min(pipeline.max_threads, grant_cap) else pipeline.max_threads)
    else
        pipeline.max_threads;
}

/// Maximum threads per threadgroup granted to `def`'s pipeline for `(inputs, cfg)`.
pub fn maxThreads(def: *Def, inputs: []const *Tensor, cfg: *Config) LaunchError!usize {
    if (inputs.len != def.inputs.len or cfg.n_out != def.outputs.len) return error.TensorShape;
    if (inputs.len > max_inputs or cfg.n_out > max_outputs) return error.TensorShape;
    if (core.dryNoPipeline()) {
        if (cachedPipeline(def, inputs, cfg)) |p| return grantedThreads(def.name, p);
        return grantedThreads(def.name, core.dry_pipeline);
    }
    const made = pipelineOf(def, inputs, cfg) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => |other| @as(LaunchError, @errorCast(other)),
    };
    return grantedThreads(def.name, made);
}

fn checkThreadGroup(name: []const u8, pipeline: metal.Pipeline, group: [3]c_int) LaunchError!void {
    if (group[0] <= 0 or group[1] <= 0 or group[2] <= 0) return error.TensorShape;
    const t01 = std.math.mul(usize, @intCast(group[0]), @intCast(group[1])) catch return error.ThreadGroupTooLarge;
    const threads = std.math.mul(usize, t01, @intCast(group[2])) catch return error.ThreadGroupTooLarge;
    const granted = grantedThreads(name, pipeline);
    if (threads > granted) {
        refused_limit = granted;
        refused_threads = threads;
        log.err("[kernel] ThreadGroupTooLarge: {s} requested {d} threads/tg > max {d}\n", .{ name, threads, granted });
        return error.ThreadGroupTooLarge;
    }
}

fn bindConstParams(p: metal.Pass, const_params: ?*const ConstParams, next_index: usize) void {
    if (const_params) |cp| {
        const slot_idx: usize = if (cp.slot) |s| s else next_index;
        p.bytes(cp.slice(), slot_idx);
    }
}

fn bindAndDispatch(pipeline: metal.Pipeline, bound: []const *Tensor, shape_infos: []const [3]bool, outputs: []const *Tensor, how: Outputs, grid_i: [3]c_int, group_i: [3]c_int, const_params: ?*const ConstParams) LaunchError!void {
    const p = try core.pass();
    p.pipeline(pipeline);
    var index: usize = 0;
    if (shape_infos.len == 0) {
        for (bound) |in| {
            core.bind(p, in, index);
            index += 1;
        }
    } else {
        for (bound, 0..) |in, i| {
            core.bind(p, in, index);
            index += 1;
            if (in.ndim == 0 or i >= shape_infos.len) continue;
            if (shape_infos[i][0]) {
                p.bytes(std.mem.sliceAsBytes(in.shape[0..in.ndim]), index);
                index += 1;
            }
            if (shape_infos[i][1]) {
                var strides: [core.max_dims]i64 = undefined;
                for (in.strides[0..in.ndim], 0..) |s, k| strides[k] = @intCast(s);
                p.bytes(std.mem.sliceAsBytes(strides[0..in.ndim]), index);
                index += 1;
            }
            if (shape_infos[i][2]) {
                p.constant(@as(c_int, in.ndim), index);
                index += 1;
            }
        }
    }
    for (outputs, 0..) |out, i| {
        if ((how == .into and i == 0) or how == .disjoint) core.bindOutDisjoint(p, out, index) else core.bindOut(p, out, index);
        index += 1;
    }
    bindConstParams(p, const_params, index);
    const grid: metal.Size = .{ .x = @intCast(grid_i[0]), .y = @intCast(grid_i[1]), .z = @intCast(grid_i[2]) };
    core.dispatch(p, grid, .{
        .x = @min(@as(usize, @intCast(group_i[0])), grid.x),
        .y = @min(@as(usize, @intCast(group_i[1])), grid.y),
        .z = @min(@as(usize, @intCast(group_i[2])), grid.z),
    });
}

/// `launch` writing its outputs into `dsts`, the caller's tensors, instead of new ones: a pending update is settled
/// first, and a shared or strided destination is copied first so the write never reaches another holder.
pub fn launchInPlace(def: *Def, inputs: []const *Tensor, cfg: *Config, dsts: []*Tensor) LaunchError!void {
    if (inputs.len != def.inputs.len or cfg.n_out != def.outputs.len or dsts.len != cfg.n_out) return error.TensorShape;
    try validateLaunchDims(cfg.grid, cfg.group);
    for (dsts, 0..) |dst, i| {
        if (dst.dtype != cfg.out_dtypes[i]) return error.TensorShape;
    }

    var bound: [max_inputs]*Tensor = undefined;
    var copied: [max_inputs]bool = @splat(false);
    if (inputs.len > bound.len) return error.TensorShape;
    if (bindingSlots(def, inputs, cfg.n_out) > metal.max_buffer_slots)
        return core.refusing("a kernel launch binds more buffer slots than Metal allows", error.TensorUnsupported);
    var n_bound: usize = 0;
    defer for (bound[0..n_bound], copied[0..n_bound]) |t, c| {
        if (c) core.release(t);
    };
    try bindInputs(inputs, def.ensure_row_contiguous, &bound, &copied, &n_bound);

    const pipeline = try launchPipeline(def, bound[0..n_bound], cfg);
    try checkThreadGroup(def.name, pipeline, cfg.group);

    for (dsts) |dst| {
        if (dst.pending != null) try ops.settle(dst);
        const in_place = !dst.repeats() and dst.rowContiguous() and try core.sole(dst.store);
        if (!in_place) {
            if (core.arenaActive() and dst.store.origin != .arena) {
                return core.refusing("in-place kernel launch onto a non-sole or non-contiguous persistent store during an active arena execution", error.PlanEscape);
            }
            core.adopt(dst, try ops.contiguousCopy(dst));
        }
        core.countUpdate(in_place);
    }

    try bindAndDispatch(pipeline, bound[0..n_bound], if (def.has_shape_infos) def.shape_infos else &.{}, dsts, .fresh, cfg.grid, cfg.group, null);
}

/// `launch` whose last output (u32 [core.counter_page_words]) is the engine's counter page, read and written: counted
/// launches run in the order they were made, and each must leave the page's counters zero. `outputs`' last is a handle
/// on the page.
pub fn launchCounted(def: *Def, inputs: []const *Tensor, cfg: *Config, outputs: []*Tensor) LaunchError!void {
    return launchWith(def, inputs, cfg, outputs, .counted);
}

/// Where a launch's outputs go: fresh; its one output over a tensor (bound disjoint); fresh and bound as the writes
/// into it are; or its last output the counter page.
const Outputs = union(enum) { fresh, into: *Tensor, disjoint, counted };

fn launchWith(def: *Def, inputs: []const *Tensor, cfg: *Config, outputs: []*Tensor, how: Outputs) LaunchError!void {
    if (core.intoArmed()) |dst| for (inputs) |in| if (in.store == dst) return core.refusing("a launch whose output `into` names reads it too", error.TensorUnsupported);
    if (inputs.len != def.inputs.len or cfg.n_out != def.outputs.len or outputs.len != cfg.n_out) return error.TensorShape;
    if ((how == .into or how == .counted) and cfg.n_out == 0) return error.TensorShape;
    try validateLaunchDims(cfg.grid, cfg.group);

    // A kernel that asks for row-contiguous inputs gets a copy of each input that is not.
    var bound: [max_inputs]*Tensor = undefined;
    var copied: [max_inputs]bool = @splat(false);
    if (inputs.len > bound.len) return error.TensorShape;
    if (bindingSlots(def, inputs, cfg.n_out) > metal.max_buffer_slots)
        return core.refusing("a kernel launch binds more buffer slots than Metal allows", error.TensorUnsupported);
    var n_bound: usize = 0;
    defer for (bound[0..n_bound], copied[0..n_bound]) |t, c| {
        if (c) core.release(t);
    };
    try bindInputs(inputs, def.ensure_row_contiguous, &bound, &copied, &n_bound);

    const pipeline = try launchPipeline(def, bound[0..n_bound], cfg);
    try checkThreadGroup(def.name, pipeline, cfg.group);

    var made: usize = 0;
    errdefer for (outputs[0..made]) |t| core.release(t);
    for (0..cfg.n_out) |i| {
        outputs[i] = if (how == .into and i == 0) blk: {
            const t = how.into;
            const shape = cfg.out_shapes[i][0..cfg.out_ndims[i]];
            if (t.dtype != cfg.out_dtypes[i] or t.ndim != shape.len or !t.rowContiguous()) return error.TensorShape;
            for (t.shape[0..t.ndim], shape) |a, b| if (a != b) return error.TensorShape;
            break :blk try core.share(t);
        } else if (how == .counted and i + 1 == cfg.n_out) blk: {
            const shape = cfg.out_shapes[i][0..cfg.out_ndims[i]];
            if (cfg.out_dtypes[i] != .uint32 or shape.len != 1 or shape[0] != core.counter_page_words) return error.TensorShape;
            break :blk try core.counterPage();
        } else try core.freshOut(cfg.out_dtypes[i], cfg.out_shapes[i][0..cfg.out_ndims[i]]);
        made += 1;
    }

    try bindAndDispatch(pipeline, bound[0..n_bound], if (def.has_shape_infos) def.shape_infos else &.{}, outputs, how, cfg.grid, cfg.group, null);
}

test "kernel.ConstParams: metal_abi packing, slot accounting <= 31, collision refusal, and dry recorder bind" {
    const t = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const GridP = extern struct {
        pub const metal_abi: metal.abi.ParamsTag = .generated;
        ax: u32,
        ay: u32,
        bx: u32,
        by: u32,
        na: u32,
        nb: u32,
        b_first: u32,
        _pad: u32 = 0,
    };

    const val: GridP = .{ .ax = 12, .ay = 1, .bx = 5, .by = 1, .na = 12, .nb = 5, .b_first = 0 };
    const cp = ConstParams.of(val);
    try t.expect(cp.isValid());
    try t.expectEqual(@as(u16, 32), cp.len);
    try t.expectEqual(@as(?u8, null), cp.slot);
    try t.expectEqualSlices(u8, std.mem.asBytes(&val), cp.slice());

    // Sequential slot accounting: 30 tensor slots + 1 const_params = 31 OK; 31 + 1 = 32 rejected.
    try t.expectEqual(@as(usize, 31), try bindingSlotsWithConst(30, cp));
    try expectError(error.TensorUnsupported, bindingSlotsWithConst(31, cp));
    try t.expectEqual(@as(usize, 31), try bindingSlotsWithConst(31, null));
    try expectError(error.TensorUnsupported, bindingSlotsWithConst(32, null));

    // Explicit slot accounting: >= tensor_slots and < 31 OK; colliding or >= 31 rejected.
    const cp_slot10 = ConstParams.ofAt(val, 10);
    try t.expectEqual(@as(usize, 11), try bindingSlotsWithConst(10, cp_slot10));
    try t.expectEqual(@as(usize, 11), try bindingSlotsWithConst(8, cp_slot10));
    try expectError(error.TensorUnsupported, bindingSlotsWithConst(11, cp_slot10));
    const cp_slot31 = ConstParams.ofAt(val, 31);
    try expectError(error.TensorUnsupported, bindingSlotsWithConst(4, cp_slot31));

    // Scalar ConstParams works too.
    const cp_u32 = ConstParams.of(@as(u32, 0xCAFE_BABE));
    try t.expectEqual(@as(u16, 4), cp_u32.len);
    try t.expectEqualSlices(u8, std.mem.asBytes(&@as(u32, 0xCAFE_BABE)), cp_u32.slice());

    // Pure-CPU dry-recorder bind (zero GPU/Metal device calls): records exact bytes into expected slots.
    var rec: metal.Recorder = .{};
    defer rec.arena.deinit(std.heap.c_allocator);
    const pass: metal.Pass = .{ .cmd = null, .encoder = null, .rec = &rec };
    bindConstParams(pass, &cp, 7);
    bindConstParams(pass, &cp_slot10, 7);
    try t.expectEqual(@as(u32, (@as(u32, 1) << 7) | (@as(u32, 1) << 10)), rec.bytes_set);
    try t.expectEqual(@as(u32, 32), rec.bytes_at[7].len);
    try t.expectEqual(@as(u32, 32), rec.bytes_at[10].len);
    try t.expectEqualSlices(u8, std.mem.asBytes(&val), rec.arena.items[rec.bytes_at[7].at..][0..rec.bytes_at[7].len]);
    try t.expectEqualSlices(u8, std.mem.asBytes(&val), rec.arena.items[rec.bytes_at[10].at..][0..rec.bytes_at[10].len]);

    // LaunchOpts defaults `const_params` to null so existing callers stay source-compatible.
    const opts: LaunchOpts = .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } };
    try t.expect(opts.const_params == null);
    const opts_with_cp: LaunchOpts = .{ .grid = .{ 17, 1, 1 }, .group = .{ 128, 1, 1 }, .const_params = cp };
    try t.expect(opts_with_cp.const_params != null);
}

test "kernel.cachedPipeline honors cached pipeline max_threads without compiling" {
    const t = std.testing;
    const def = try Def.createPrecompiled("sushi_test_cached_grant", &.{"x"}, &.{"out"}, &.{}, true);
    defer def.destroy();

    var backing: [16]u8 = @splat(0);
    var store: core.Store = .{
        .buffer = .{ .raw = null },
        .at = 0,
        .ptr = &backing,
        .len = 16,
        .origin = .{ .dry = null },
    };
    var in_tensor: Tensor = .{ .store = &store, .offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 1, 8, 0, 0, 0, 0, 0, 0 }, .strides = .{ 8, 1, 0, 0, 0, 0, 0, 0 } };
    const inputs = [_]*Tensor{&in_tensor};

    var cfg: Config = .{ .grid = .{ 768, 1, 1 }, .group = .{ 768, 1, 1 } };
    try cfg.addOutput(&.{ 1, 8 }, .bfloat16);
    try cfg.addTemplate("D", .{ .int = 5632 });
    try cfg.addTemplate("DUAL", .{ .boolean = true });

    // Uncached: returns null so dryNoPipeline falls back to core.dry_pipeline.
    try t.expectEqual(@as(?metal.Pipeline, null), cachedPipeline(def, &inputs, &cfg));

    // Cached in def.instances (simulating a warmed M1 Max pipeline with max_threads = 576).
    var key_stack: [1024]u8 = undefined;
    var w: std.ArrayList(u8) = .initBuffer(&key_stack);
    try appendInstanceKey(&w, null, &inputs, &cfg);
    try def.instances.put(gpa, try gpa.dupe(u8, w.items), .{ .raw = null, .max_threads = 576 });

    const hit = cachedPipeline(def, &inputs, &cfg) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 576), grantedThreads(def.name, hit));

    // Different template arg misses the cache cleanly instead of returning a stale grant.
    var other_cfg: Config = .{ .grid = .{ 768, 1, 1 }, .group = .{ 768, 1, 1 } };
    try other_cfg.addOutput(&.{ 1, 8 }, .bfloat16);
    try other_cfg.addTemplate("D", .{ .int = 5632 });
    try other_cfg.addTemplate("DUAL", .{ .boolean = false });
    try t.expectEqual(@as(?metal.Pipeline, null), cachedPipeline(def, &inputs, &other_cfg));

    // Long instance key exceeding the 1024-byte stack buffer returns null gracefully (no panic/alloc).
    var long_cfg: Config = .{ .grid = .{ 768, 1, 1 }, .group = .{ 768, 1, 1 } };
    try long_cfg.addOutput(&.{ 1, 8 }, .bfloat16);
    var long_name: [48]u8 = @splat('K');
    for (0..24) |i| {
        long_name[0] = @intCast('A' + i);
        try long_cfg.addTemplate(&long_name, .{ .int = @intCast(100000 + i) });
    }
    try t.expectEqual(@as(?metal.Pipeline, null), cachedPipeline(def, &inputs, &long_cfg));

    // When stock.noting is active, cachedPipeline must decline even with a cached instance.
    if (!@import("../unit_split.zig").call_cooler_extern) {
        var notes: stock.Notes = .{};
        defer notes.deinit();
        stock.noting = &notes;
        defer stock.noting = null;
        try t.expectEqual(@as(?metal.Pipeline, null), cachedPipeline(def, &inputs, &cfg));
    }

    // Manifest-preloaded stock pipeline (warm restart with skipped served warm, def.instances empty):
    // cachedPipeline resolves the real metallib hashKey read-only without recording or compiling.
    if (!@import("../unit_split.zig").call_cooler_extern) {
        const wr_def = try Def.createPrecompiled(
            "sushi_mistral5_wide_write_read",
            &.{ "update", "extra", "wr", "ret", "logits", "weight", "logits2", "weight2" },
            &.{ "streams", "out" },
            &.{},
            true,
        );
        defer wr_def.destroy();
        var t_bf: Tensor = .{ .store = &store, .offset = 0, .dtype = .bfloat16, .ndim = 2, .shape = .{ 1, 8, 0, 0, 0, 0, 0, 0 }, .strides = .{ 8, 1, 0, 0, 0, 0, 0, 0 } };
        var t_f32: Tensor = .{ .store = &store, .offset = 0, .dtype = .float32, .ndim = 1, .shape = .{ 3, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 } };
        const wr_inputs = [_]*Tensor{ &t_bf, &t_bf, &t_f32, &t_f32, &t_f32, &t_bf, &t_f32, &t_bf };
        var wr_cfg: Config = .{ .grid = .{ 768, 1, 1 }, .group = .{ 768, 1, 1 } };
        try wr_cfg.addOutput(&.{ 1, 24 }, .float32);
        try wr_cfg.addOutput(&.{ 4, 1, 8 }, .bfloat16);
        try wr_cfg.addTemplate("ROTATE0", .{ .boolean = false });
        try wr_cfg.addTemplate("ROTATE1", .{ .boolean = false });
        try wr_cfg.addTemplate("D", .{ .int = 5632 });
        try wr_cfg.addTemplate("MAX_FORGET", .{ .int = @bitCast(@as(f32, 0.1)) });
        try wr_cfg.addTemplate("EXTRA", .{ .boolean = true });
        try wr_cfg.addTemplate("EPS", .{ .int = @bitCast(@as(f32, 1e-5)) });
        try wr_cfg.addTemplate("EPS2", .{ .int = @bitCast(@as(f32, 1e-5)) });
        try wr_cfg.addTemplate("DUAL", .{ .boolean = true });
        try wr_cfg.addTemplate("ROT_EXTRA", .{ .int = 3 });

        var resolved: custom.Resolved = .{};
        try t.expect(resolveForPeek(wr_def, &wr_inputs, &wr_cfg, &resolved));
        const stock_key = if (resolved.n_flags == 0 and resolved.n_ints == 0) resolved.fnName() else resolved.hashKey();
        try t.expectEqual(@as(?metal.Pipeline, null), cachedPipeline(wr_def, &wr_inputs, &wr_cfg));

        const reg = @import("pipeline_registry.zig");
        const gen_before = reg.generationCount();
        try t.expect(try stock.preload(.{ .kind = .stock_flags, .function = resolved.fnName(), .key = stock_key }, .{ .raw = null, .max_threads = 576 }));
        defer stock.forget(stock_key);

        const preloaded_hit = cachedPipeline(wr_def, &wr_inputs, &wr_cfg) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 576), grantedThreads(wr_def.name, preloaded_hit));
        try t.expectEqual(gen_before, reg.generationCount());

        // Same warm-restart stock peek check for `sushi_m5_gdp_step1` (M1 Ultra 832-thread grant across COLD=true/false, #1643).
        const gdp_def = try Def.createPrecompiled(
            "sushi_m5_gdp_step1",
            &.{ "packed_in", "filter", "hist", "alog", "bias", "weight" },
            &.{ "state", "out", "next_hist" },
            &.{},
            true,
        );
        defer gdp_def.destroy();
        const gdp_inputs = [_]*Tensor{ &t_bf, &t_bf, &t_f32, &t_f32, &t_f32, &t_bf };
        for ([_]bool{ true, false }) |cold| {
            var gdp_cfg: Config = .{ .grid = .{ 40 * 1024, 1, 1 }, .group = .{ 1024, 1, 1 } };
            try gdp_cfg.addOutput(&.{ 40, 64, 128 }, .float32);
            try gdp_cfg.addOutput(&.{ 1, 2560 }, .bfloat16);
            try gdp_cfg.addOutput(&.{ 3, 28160 }, .float32);
            try gdp_cfg.addTemplate("HEADS", .{ .int = 40 });
            try gdp_cfg.addTemplate("COLD", .{ .boolean = cold });
            try gdp_cfg.addTemplate("BOUNDED", .{ .boolean = true });
            try gdp_cfg.addTemplate("LOWER", .{ .int = @bitCast(@as(f32, -20.0)) });
            try gdp_cfg.addTemplate("BEFORE", .{ .boolean = false });
            try gdp_cfg.addTemplate("EPS", .{ .int = @bitCast(@as(f32, 1e-5)) });

            var gdp_res: custom.Resolved = .{};
            try t.expect(resolveForPeek(gdp_def, &gdp_inputs, &gdp_cfg, &gdp_res));
            const gdp_key = if (gdp_res.n_flags == 0 and gdp_res.n_ints == 0) gdp_res.fnName() else gdp_res.hashKey();
            try t.expectEqual(@as(?metal.Pipeline, null), cachedPipeline(gdp_def, &gdp_inputs, &gdp_cfg));

            const gdp_gen = reg.generationCount();
            try t.expect(try stock.preload(.{ .kind = .stock_flags, .function = gdp_res.fnName(), .key = gdp_key }, .{ .raw = null, .max_threads = 832 }));
            defer stock.forget(gdp_key);

            const gdp_hit = cachedPipeline(gdp_def, &gdp_inputs, &gdp_cfg) orelse return error.TestUnexpectedResult;
            try t.expectEqual(@as(usize, 832), grantedThreads(gdp_def.name, gdp_hit));
            try t.expectEqual(gdp_gen, reg.generationCount());
        }
    }
}
