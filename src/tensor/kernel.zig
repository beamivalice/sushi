//! Custom kernels on the engine: the kernel a caller made with `mlx_fast_metal_kernel_new`, launched on tensors of
//! ours. Every instantiation resolves exclusively to a precompiled function in `sushi.metallib` via `metallib_catalog`,
//! with zero runtime Metal source compilation; an unregistered kernel is refused by name.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("../metal.zig");
const log = @import("../log.zig");
const resolve_abi = @import("../metallib_resolve_abi.zig");
const custom = @import("metallib_custom.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");
const expectError = @import("../test_expect.zig").expectError;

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
    /// A mirror that could not hold what its MLX config was given: a launch through it is refused.
    partial: bool = false,
    /// A mirror of MLX's config whose grid or thread group was set inside the engine's scope: MLX's own config is
    /// given them when it next launches on MLX's side, not before.
    behind: bool = false,
    /// The pipeline of the last launch, for a config that outlives its launch. The outputs and template values only
    /// change through `addOutput` and `addTemplate`, which clear it; a launch checks the kernel and the inputs.
    last: ?Last = null,
    /// Per `addOutput` and `addTemplate` call, in the order made: whether it was an output. MLX's config is filled
    /// in this order.
    order: [max_outputs + max_template_args]bool = undefined,
    /// MLX's config of the same contents, made when a config of the engine's own first launches on MLX's side.
    twin: ?*anyopaque = null,

    const Last = struct {
        def: u64,
        n_in: u8,
        sig: [2 * max_inputs]u8,
        pipeline: metal.Pipeline,
    };

    pub fn addOutput(c: *Config, shape: []const c_int, dtype: Dtype) core.Error!void {
        c.last = null;
        if (c.n_out == max_outputs or shape.len > core.max_dims) return error.TensorShape;
        c.order[c.n_out + c.n_targs] = true;
        @memcpy(c.out_shapes[c.n_out][0..shape.len], shape);
        c.out_ndims[c.n_out] = @intCast(shape.len);
        c.out_dtypes[c.n_out] = dtype;
        c.n_out += 1;
    }

    pub fn addTemplate(c: *Config, name: []const u8, value: TemplateValue) core.Error!void {
        c.last = null;
        if (c.n_targs == max_template_args or name.len > 48) return error.TensorShape;
        c.order[c.n_out + c.n_targs] = false;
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
    /// MLX's kernel of the same source, made when a kernel of the engine's own first launches on MLX's side.
    twin: ?*anyopaque = null,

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

fn instanceOf(def: *Def, inputs: []const *Tensor, cfg: *const Config) !metal.Pipeline {
    key_builds += 1;
    key_buf.clearRetainingCapacity();
    for (cfg.targs[0..cfg.n_targs]) |arg| {
        try key_buf.appendSlice(gpa, arg.name[0..arg.name_len]);
        try key_buf.append(gpa, 0);
        switch (arg.value) {
            .int => |v| try key_buf.print(gpa, "i{d}", .{v}),
            .boolean => |v| try key_buf.print(gpa, "b{d}", .{@intFromBool(v)}),
            .dtype => |d| try key_buf.print(gpa, "t{d}", .{@backingInt(d)}),
        }
        try key_buf.append(gpa, 0);
    }
    try key_buf.append(gpa, 1);
    for (inputs) |in| {
        try key_buf.append(gpa, @intCast(@backingInt(in.dtype)));
        try key_buf.append(gpa, passing(in));
    }
    for (cfg.out_dtypes[0..cfg.n_out]) |d| try key_buf.append(gpa, @intCast(@backingInt(d)));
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
    if (inputs.len > max_inputs or dsts.len > max_outputs) return error.TensorShape;
    if (spec.shape_infos.len != 0 and spec.shape_infos.len != inputs.len) return error.TensorShape;
    try validateLaunchDims(grid, group);
    if (bindingSlotsFor(spec.shape_infos, inputs, dsts.len) > metal.max_buffer_slots)
        return core.refusing("a kernel launch binds more buffer slots than Metal allows", error.TensorUnsupported);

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

    try bindAndDispatch(pipeline, bound[0..n_bound], spec.shape_infos, dsts, .fresh, grid, group);
}

fn launchPrecompiledWith(spec: Precompiled, inputs: []const *Tensor, opts: LaunchOpts, outputs: []*Tensor, how: Outputs) LaunchError!void {
    if (core.intoArmed()) |dst| for (inputs) |in| if (in.store == dst) return core.refusing("a launch whose output `into` names reads it too", error.TensorUnsupported);
    if (inputs.len > max_inputs or opts.outs.len > max_outputs or outputs.len != opts.outs.len) return error.TensorShape;
    if ((how == .into or how == .counted) and opts.outs.len == 0) return error.TensorShape;
    if (spec.shape_infos.len != 0 and spec.shape_infos.len != inputs.len) return error.TensorShape;
    try validateLaunchDims(opts.grid, opts.group);
    if (bindingSlotsFor(spec.shape_infos, inputs, opts.outs.len) > metal.max_buffer_slots)
        return core.refusing("a kernel launch binds more buffer slots than Metal allows", error.TensorUnsupported);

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

    try bindAndDispatch(pipeline, bound[0..n_bound], spec.shape_infos, outputs, how, opts.grid, opts.group);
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

fn checkThreadGroup(name: []const u8, pipeline: metal.Pipeline, group: [3]c_int) LaunchError!void {
    if (group[0] <= 0 or group[1] <= 0 or group[2] <= 0) return error.TensorShape;
    const t01 = std.math.mul(usize, @intCast(group[0]), @intCast(group[1])) catch return error.ThreadGroupTooLarge;
    const threads = std.math.mul(usize, t01, @intCast(group[2])) catch return error.ThreadGroupTooLarge;
    const granted = if (comptime builtin.is_test)
        (if (std.mem.startsWith(u8, name, grant_cap_name)) @min(pipeline.max_threads, grant_cap) else pipeline.max_threads)
    else
        pipeline.max_threads;
    if (threads > granted) {
        refused_limit = granted;
        refused_threads = threads;
        return error.ThreadGroupTooLarge;
    }
}

fn bindAndDispatch(pipeline: metal.Pipeline, bound: []const *Tensor, shape_infos: []const [3]bool, outputs: []const *Tensor, how: Outputs, grid_i: [3]c_int, group_i: [3]c_int) LaunchError!void {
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

    try bindAndDispatch(pipeline, bound[0..n_bound], if (def.has_shape_infos) def.shape_infos else &.{}, dsts, .fresh, cfg.grid, cfg.group);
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

    try bindAndDispatch(pipeline, bound[0..n_bound], if (def.has_shape_infos) def.shape_infos else &.{}, outputs, how, cfg.grid, cfg.group);
}

// ── Tests ──

const testing = std.testing;
const mlx = @import("../mlx.zig");

fn floats(vals: []const f32) !*Tensor {
    return core.fromHost(std.mem.sliceAsBytes(vals), .float32, &.{@intCast(vals.len)});
}

fn ints(vals: []const i32) !*Tensor {
    return core.fromHost(std.mem.sliceAsBytes(vals), .int32, &.{@intCast(vals.len)});
}

fn oneOutput(cfg: *Config, n: c_int) !void {
    try cfg.addOutput(&.{n}, .float32);
    cfg.grid = .{ n, 1, 1 };
    cfg.group = .{ n, 1, 1 };
}

/// Launches `def` on `x` and returns the output's four floats.
fn run(def: *Def, x: *Tensor, cfg: *Config) ![4]f32 {
    var out: [1]*Tensor = undefined;
    try launch(def, &.{x}, cfg, &out);
    defer core.release(out[0]);
    return std.mem.bytesAsSlice(f32, try core.hostBytes(out[0]))[0..4].*;
}

test "kernel: a repeated launch builds no instance key, whether its config is kept or made anew" {
    try mlx.requireGpu();
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    try cfg.addTemplate("K", .{ .int = 101 });
    const before = key_builds;
    const made = core.pipelines;
    try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &cfg));
    try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &cfg));
    try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &cfg));
    try testing.expectEqual(before + 1, key_builds);
    try testing.expectEqual(made + 1, core.pipelines);

    // A config made anew for each launch, as the DeepSeek kernels do, answers the same way.
    const fresh_before = key_builds;
    for (0..3) |_| {
        var again: Config = .{};
        try oneOutput(&again, 4);
        try again.addTemplate("K", .{ .int = 101 });
        try testing.expectEqual([4]f32{ 102, 103, 104, 105 }, try run(def, x, &again));
    }
    try testing.expectEqual(fresh_before, key_builds);
    try testing.expectEqual(made + 1, core.pipelines);
}

test "kernel: a changed input dtype launches the pipeline of that dtype" {
    try mlx.requireGpu();
    const router = @import("../moe_router.zig");
    const def = try Def.create("sushi_moe_router_softmax", &.{"logits"}, &.{ "inds", "scores" }, router.ROUTER_SOURCES[0], "", true, false);
    const vals = [_]f32{ 0.1, 3.0, -1.0, 2.0, 0.5, -0.5, 4.0, 0.2 };
    const xf = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 8 });
    defer core.release(xf);
    const xb = try ops.astype(xf, .bfloat16);
    defer core.release(xb);
    var cfg: Config = .{};
    try cfg.addOutput(&.{ 1, 2 }, .uint32);
    try cfg.addOutput(&.{ 1, 2 }, .bfloat16);
    try cfg.addTemplate("TOUT", .{ .dtype = .bfloat16 });
    try cfg.addTemplate("NE", .{ .int = 8 });
    try cfg.addTemplate("NK", .{ .int = 2 });
    try cfg.addTemplate("TG", .{ .int = 32 });
    try cfg.addTemplate("NORM", .{ .int = 1 });
    cfg.grid = .{ 32, 1, 1 };
    cfg.group = .{ 32, 1, 1 };
    const runInds = struct {
        fn call(d: *Def, x: *Tensor, c: *Config) ![2]u32 {
            var outs: [2]*Tensor = undefined;
            try launch(d, &.{x}, c, &outs);
            defer for (outs) |o| core.release(o);
            return std.mem.bytesAsSlice(u32, try core.hostBytes(outs[0]))[0..2].*;
        }
    }.call;
    try testing.expectEqual([2]u32{ 6, 1 }, try runInds(def, xf, &cfg));
    const made = core.pipelines;
    const keys = key_builds;
    try testing.expectEqual([2]u32{ 6, 1 }, try runInds(def, xb, &cfg));
    try testing.expectEqual(made + 1, core.pipelines);
    try testing.expectEqual(keys + 1, key_builds);
    try testing.expectEqual([2]u32{ 6, 1 }, try runInds(def, xf, &cfg));
    try testing.expectEqual(made + 1, core.pipelines);
    try testing.expectEqual(keys + 1, key_builds);
}

test "kernel: a dry pass that makes its pipelines leaves a real launch of the same instantiation its real pipeline, through a kept config and a new one" {
    try mlx.requireGpu();
    const router = @import("../moe_router.zig");
    const def = try Def.create("sushi_moe_router_softmax", &.{"logits"}, &.{ "inds", "scores" }, router.ROUTER_SOURCES[0], "", true, false);
    const vals = [_]f32{ 0.1, 3.0, -1.0, 2.0, 0.5, -0.5, 4.0, 0.2, 1.5 };
    const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 9 });
    defer core.release(x);
    const configured = struct {
        fn f() !Config {
            var cfg: Config = .{};
            try cfg.addOutput(&.{ 1, 2 }, .uint32);
            try cfg.addOutput(&.{ 1, 2 }, .float32);
            try cfg.addTemplate("TOUT", .{ .dtype = .float32 });
            // An expert count no load launches: the instantiation is this test's.
            try cfg.addTemplate("NE", .{ .int = 9 });
            try cfg.addTemplate("NK", .{ .int = 2 });
            try cfg.addTemplate("TG", .{ .int = 32 });
            try cfg.addTemplate("NORM", .{ .int = 1 });
            cfg.grid = .{ 32, 1, 1 };
            cfg.group = .{ 32, 1, 1 };
            return cfg;
        }
    }.f;
    var kept = try configured();
    const before = core.pipelines;
    {
        const plan_api = @import("plan/plan_api.zig");
        var recorder = plan_api.Recorder.begin(testing.allocator);
        defer recorder.deinit();
        var driver: plan_api.Driver = .{ .gpa = testing.allocator };
        defer driver.deinit();
        core.dry_makes = true;
        defer core.dry_makes = false;
        try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &recorder);
        var outs: [2]*Tensor = undefined;
        launch(def, &.{x}, &kept, &outs) catch |e| {
            core.endRecording() catch {};
            return e;
        };
        for (outs) |o| core.release(o);
        try core.endRecording();
        var tr = try recorder.end();
        tr.deinit();
    }
    const made = core.pipelines;
    try testing.expectEqual(before + 1, made);
    var fresh = try configured();
    for ([_]*Config{ &kept, &fresh }) |cfg| {
        var outs: [2]*Tensor = undefined;
        try launch(def, &.{x}, cfg, &outs);
        defer for (outs) |o| core.release(o);
        try testing.expectEqual([2]u32{ 6, 1 }, std.mem.bytesAsSlice(u32, try core.hostBytes(outs[0]))[0..2].*);
    }
    try testing.expectEqual(made, core.pipelines);
}

test "kernel: two kernels launched in turn through one config each take their own pipeline" {
    try mlx.requireGpu();
    const sparse = @import("../sparse_select.zig");
    const full = try Def.create("sushi_topk", &.{ "x", "kk" }, &.{"out"}, sparse.TOPK_SOURCE, sparse.TOPK_HEADER, true, false);
    const chunk = try Def.create("sushi_topk_chunk", &.{ "x", "kk" }, &.{"out"}, sparse.TOPK_CHUNK_SOURCE, sparse.TOPK_HEADER, true, false);
    const vals = [_]f32{ 1, 2, 3, 4, 10, 20, 30, 40 };
    const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .float32, &.{ 1, 8 });
    defer core.release(x);
    const kk = try ints(&.{ 2, 2 });
    defer core.release(kk);
    var cfg: Config = .{};
    try cfg.addOutput(&.{ 1, 2 }, .int32);
    try cfg.addTemplate("TG", .{ .int = 32 });
    cfg.grid = .{ 32, 1, 1 };
    cfg.group = .{ 32, 1, 1 };
    const runPick = struct {
        fn call(d: *Def, ins: []const *Tensor, c: *Config) ![2]i32 {
            var out: [1]*Tensor = undefined;
            try launch(d, ins, c, &out);
            defer core.release(out[0]);
            return std.mem.bytesAsSlice(i32, try core.hostBytes(out[0]))[0..2].*;
        }
    }.call;
    try testing.expectEqual([2]i32{ 6, 7 }, try runPick(full, &.{ x, kk }, &cfg));
    try testing.expectEqual([2]i32{ 2, 3 }, try runPick(chunk, &.{ x, kk }, &cfg));
    try testing.expectEqual([2]i32{ 6, 7 }, try runPick(full, &.{ x, kk }, &cfg));
}

test "kernel: a template value added to a launched config changes the pipeline the next launch takes" {
    try mlx.requireGpu();
    const source = "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);";
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, source, "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    try cfg.addTemplate("K", .{ .int = 105 });
    try testing.expectEqual([4]f32{ 106, 107, 108, 109 }, try run(def, x, &cfg));
    const made = core.pipelines;
    try cfg.addTemplate("L", .{ .int = 1 });
    try testing.expectEqual([4]f32{ 106, 107, 108, 109 }, try run(def, x, &cfg));
    try testing.expectEqual(made + 1, core.pipelines);

    // Two configs of one kernel at different values keep their own pipelines.
    var other: Config = .{};
    try oneOutput(&other, 4);
    try other.addTemplate("K", .{ .int = 109 });
    try testing.expectEqual([4]f32{ 110, 111, 112, 113 }, try run(def, x, &other));
    try testing.expectEqual([4]f32{ 106, 107, 108, 109 }, try run(def, x, &cfg));
    try testing.expectEqual([4]f32{ 110, 111, 112, 113 }, try run(def, x, &other));
}

test "kernel: more instantiations than a kernel remembers each launch their own pipeline" {
    try mlx.requireGpu();
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    for (0..2) |_| for (0..recent_slots + 4) |k| {
        var cfg: Config = .{};
        try oneOutput(&cfg, 4);
        try cfg.addTemplate("K", .{ .int = @intCast(k) });
        const add: f32 = @floatFromInt(k);
        try testing.expectEqual([4]f32{ 1 + add, 2 + add, 3 + add, 4 + add }, try run(def, x, &cfg));
    };
}

test "kernel: a launch with more template arguments than a kernel remembers builds its key each time and launches right" {
    try mlx.requireGpu();
    const wide = recent_targs + 1;
    const sum = comptime blk: {
        var text: []const u8 = "float(0";
        for (0..wide) |i| text = text ++ std.fmt.comptimePrint(" + A{d}", .{i});
        break :blk text ++ ")";
    };
    const def = try Def.create("sushi_test_wide_targs", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + " ++ sum ++ ";", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    const want: f32 = wide;
    const before = key_builds;
    for (0..2) |_| {
        var cfg: Config = .{};
        try oneOutput(&cfg, 4);
        inline for (0..wide) |i| try cfg.addTemplate(std.fmt.comptimePrint("A{d}", .{i}), .{ .int = 1 });
        try testing.expectEqual([4]f32{ 1 + want, 2 + want, 3 + want, 4 + want }, try run(def, x, &cfg));
    }
    try testing.expectEqual(before + 2, key_builds);
}

test "kernel: launches into one tensor over disjoint ranges run with no barrier between, and a reader after sees them all" {
    try mlx.requireGpu();
    const n: c_int = 1024;
    const part = try Def.create("sushi_test_range_copy", &.{ "x", "r" }, &.{"out"}, "uint i = thread_position_in_grid.x; if (i >= uint(r[0]) && i < uint(r[1])) out[i] = x[i];", "", true, false);
    const bump = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    var vals: [1024]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const x = try floats(&vals);
    defer core.release(x);
    var cfg: Config = .{};
    try cfg.addOutput(&.{n}, .float32);
    cfg.grid = .{ n, 1, 1 };
    cfg.group = .{ 256, 1, 1 };
    var add_cfg = cfg;
    try add_cfg.addTemplate("K", .{ .int = 2 });
    var ranges: [4]*Tensor = undefined;
    for (&ranges, 0..) |*r, k| r.* = try ints(&.{ @intCast(k * 256), @intCast(k * 256 + 256) });
    defer for (ranges) |r| core.release(r);
    var plane: [1]*Tensor = undefined;
    const barriers = core.stats().barriers;
    try launchDisjoint(part, &.{ x, ranges[0] }, &cfg, &plane);
    for (ranges[1..]) |r| {
        var next: [1]*Tensor = undefined;
        try launchInto(part, &.{ x, r }, &cfg, &next, plane[0]);
        core.release(plane[0]);
        plane[0] = next[0];
    }
    defer core.release(plane[0]);
    try testing.expectEqual(barriers, core.stats().barriers);
    var out: [1]*Tensor = undefined;
    try launch(bump, &.{plane[0]}, &add_cfg, &out);
    defer core.release(out[0]);
    const got = std.mem.bytesAsSlice(f32, try core.hostBytes(out[0]));
    for (got[0..1024], 0..) |v, i| try testing.expectEqual(@as(f32, @floatFromInt(i + 2)), v);
}

test "kernel: a launch's output is the tensor `core.into` names, recorded state-owned; a launch that reads it, an elementwise op and a recording begun with one armed are refused by name" {
    try mlx.requireGpu();
    const plan = @import("plan/plan_api.zig");
    const def = try Def.create("sushi_test_add", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x] + float(K);", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    const dst = try core.fresh(.float32, &.{4});
    defer core.release(dst);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    try cfg.addTemplate("K", .{ .int = 2 });
    var rec = plan.Recorder.begin(testing.allocator);
    defer rec.deinit();
    {
        try core.beginRecording(.real, &rec);
        defer core.endRecording() catch {};
        const g = try core.into(dst);
        defer g.end();
        var out: [1]*Tensor = undefined;
        try launch(def, &.{x}, &cfg, &out);
        defer core.release(out[0]);
        try g.taken(out[0]);
        try testing.expect(out[0].store == dst.store);
    }
    try testing.expect(rec.asks.items[0].external);
    try testing.expectEqualSlices(f32, &.{ 3, 4, 5, 6 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(dst))));
    {
        const g = try core.into(dst);
        defer g.end();
        var out: [1]*Tensor = undefined;
        try expectError(error.TensorUnsupported, launch(def, &.{dst}, &cfg, &out));
    }
    {
        // An elementwise op's output, an input's copy or a cast as often as a result, takes no `into`.
        const g = try core.into(dst);
        defer g.end();
        const sum = try ops.binary(.add, x, x);
        defer core.release(sum);
        try testing.expect(sum.store != dst.store);
        try expectError(error.TensorUnsupported, g.taken(sum));
        try expectError(error.TensorUnsupported, core.beginRecording(.real, &rec));
    }
}

test "kernel: a counted launch's last threadgroup reads what every threadgroup wrote and leaves the counters zero, and counted launches on the same inputs run in order" {
    try mlx.requireGpu();
    const groups = 256;
    const src =
        \\const uint g = threadgroup_position_in_grid.x;
        \\device atomic_uint *c = (device atomic_uint *)ctr;
        \\threadgroup bool last[1];
        \\if (thread_index_in_threadgroup == 0) {
        \\  atomic_store_explicit(c + CTR + g, x[g], memory_order_relaxed);
        \\  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        \\  last[0] = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed) == uint(G - 1);
        \\  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (!last[0] || thread_index_in_threadgroup != 0) return;
        \\uint sum = 0;
        \\for (uint i = 0; i < uint(G); i++) sum += atomic_load_explicit(c + CTR + i, memory_order_relaxed);
        \\out[0] = sum;
        \\atomic_store_explicit(c, 0u, memory_order_relaxed);
    ;
    const def = try Def.create("sushi_test_counted_sum", &.{"x"}, &.{ "out", "ctr" }, src, "", true, false);
    var vals: [groups]u32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @intCast(3 * i + 1);
    const x = try core.fromHost(std.mem.sliceAsBytes(&vals), .uint32, &.{groups});
    defer core.release(x);
    var cfg: Config = .{};
    try cfg.addOutput(&.{1}, .uint32);
    try cfg.addOutput(&.{core.counter_page_words}, .uint32);
    try cfg.addTemplate("G", .{ .int = groups });
    try cfg.addTemplate("CTR", .{ .int = core.counter_words });
    cfg.grid = .{ groups * 32, 1, 1 };
    cfg.group = .{ 32, 1, 1 };
    var outs: [2][2]*Tensor = undefined;
    const barriers = core.stats().barriers;
    for (&outs) |*o| try launchCounted(def, &.{x}, &cfg, o);
    defer for (outs) |o| for (o) |t| core.release(t);
    var want: u32 = 0;
    for (vals) |v| want += v;
    for (outs) |o| try testing.expectEqual(want, std.mem.bytesAsSlice(u32, try core.hostBytes(o[0]))[0]);
    // The second launch read nothing the first wrote but the page, and still waited for it.
    try testing.expect(core.stats().barriers > barriers);
    for (std.mem.bytesAsSlice(u32, try core.hostBytes(outs[1][1]))[0..core.counter_words]) |w| try testing.expectEqual(@as(u32, 0), w);
}

test "kernel: an unregistered custom kernel is refused with MetalCompile and compiles no source" {
    try mlx.requireGpu();
    const def = try Def.create("sushi_unregistered_kernel_probe", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x];", "", true, false);
    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    var cfg: Config = .{};
    try oneOutput(&cfg, 4);
    var out: [1]*Tensor = undefined;
    const before = core.pipelines;
    try expectError(error.MetalCompile, launch(def, &.{x}, &cfg, &out));
    try testing.expectEqual(before, core.pipelines);
}

test "kernel: Def.create ignores commented shape tokens and Def.destroy frees cleanly" {
    const def = try Def.create(
        "sushi_comment_shape_probe",
        &.{"x"},
        &.{"out"},
        "// x_shape x_strides\n/* x_ndim */\nout[thread_position_in_grid.x] = x[thread_position_in_grid.x];",
        "",
        true,
        false,
    );
    defer def.destroy();
    try testing.expectEqual([3]bool{ false, false, false }, def.shape_infos[0]);
}

test "kernel: launch and launchInPlace refuse binding counts past Metal buffer slot capacity" {
    try mlx.requireGpu();
    // 8 1-D inputs each referencing _shape, _strides, _ndim (4 slots each = 32) + 1 output = 33 slots > 31.
    const names = [_][]const u8{ "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7" };
    const src =
        \\out[0] = a0[0] + a1[0] + a2[0] + a3[0] + a4[0] + a5[0] + a6[0] + a7[0]
        \\  + a0_shape[0] + a0_strides[0] + a0_ndim
        \\  + a1_shape[0] + a1_strides[0] + a1_ndim
        \\  + a2_shape[0] + a2_strides[0] + a2_ndim
        \\  + a3_shape[0] + a3_strides[0] + a3_ndim
        \\  + a4_shape[0] + a4_strides[0] + a4_ndim
        \\  + a5_shape[0] + a5_strides[0] + a5_ndim
        \\  + a6_shape[0] + a6_strides[0] + a6_ndim
        \\  + a7_shape[0] + a7_strides[0] + a7_ndim;
    ;
    const def = try Def.create("sushi_over_slots_probe", &names, &.{"out"}, src, "", true, false);
    defer def.destroy();

    const x = try floats(&.{1.0});
    defer core.release(x);
    const ins = [_]*Tensor{ x, x, x, x, x, x, x, x };
    var cfg: Config = .{};
    try oneOutput(&cfg, 1);
    var out: [1]*Tensor = undefined;
    try expectError(error.TensorUnsupported, launch(def, &ins, &cfg, &out));

    const dst = try floats(&.{0.0});
    defer core.release(dst);
    var dsts = [_]*Tensor{dst};
    try expectError(error.TensorUnsupported, launchInPlace(def, &ins, &cfg, &dsts));
}

test "kernel: Def.createPrecompiled and launchPrecompiled dispatch with zero source duplication and zero key builds" {
    try mlx.requireGpu();
    // 1. Def.createPrecompiled skips source/header duplication and preserves explicit shape_infos.
    const pre_def = try Def.createPrecompiled("sushi_test_add", &.{"x"}, &.{"out"}, &.{.{ true, false, false }}, true);
    defer pre_def.destroy();
    try testing.expectEqual(@as(usize, 0), pre_def.source.len);
    try testing.expectEqual(@as(usize, 0), pre_def.header.len);
    try testing.expectEqual([3]bool{ true, false, false }, pre_def.shape_infos[0]);

    // 2. Direct launchPrecompiled via catalog.Resolved (fresh + in-place) builds zero instance keys.
    // Use a distinct constant (173) so `tensor.pipeline_cache`'s cold-compile check for `K = 77` stays isolated.
    var resolved: catalog.Resolved = .{};
    const rt_in = [_]catalog.RuntimeInput{.{ .name = "x", .dtype = .float32 }};
    const rt_targs = [_]catalog.RuntimeTarg{.{ .name = "K", .value = .{ .int = 173 } }};
    try testing.expect(catalog.resolve("sushi_test_add", &rt_in, &.{.float32}, &rt_targs, &resolved));

    var flags_buf: [catalog.max_fc_bools]metal.Flag = undefined;
    var ints_buf: [catalog.max_fc_ints]metal.IntConstant = undefined;
    const spec = Precompiled.fromResolved(&resolved, &flags_buf, &ints_buf, true);

    const x = try floats(&.{ 1, 2, 3, 4 });
    defer core.release(x);
    const keys_before = key_builds;
    var out: [1]*Tensor = undefined;
    try launchPrecompiled(spec, &.{x}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &out);
    defer core.release(out[0]);
    try testing.expectEqual(keys_before, key_builds);
    try testing.expectEqual([4]f32{ 174, 175, 176, 177 }, std.mem.bytesAsSlice(f32, try core.hostBytes(out[0]))[0..4].*);

    // 3. Direct launchPrecompiled without pre-built hash_key (stack-formatted FC hash key) + in-place launch.
    const direct_spec: Precompiled = .{
        .fn_name = resolved.fnName(),
        .flags = flags_buf[0..resolved.n_flags],
        .ints = ints_buf[0..resolved.n_ints],
    };
    const dst = try floats(&.{ 0, 0, 0, 0 });
    defer core.release(dst);
    var dsts = [_]*Tensor{dst};
    try launchPrecompiledInPlace(direct_spec, &.{x}, .{ 4, 1, 1 }, .{ 4, 1, 1 }, &dsts);
    try testing.expectEqual(keys_before, key_builds);
    try testing.expectEqual([4]f32{ 174, 175, 176, 177 }, std.mem.bytesAsSlice(f32, try core.hostBytes(dst))[0..4].*);

    // 4. Slot-cap, non-positive dims, empty-outs into/counted, and duplicate/canonical FC guards on launchPrecompiled.
    const many_shapes: [8][3]bool = @splat(.{ true, true, true });
    const over_spec: Precompiled = .{
        .fn_name = resolved.fnName(),
        .shape_infos = &many_shapes,
    };
    const ins8 = [_]*Tensor{ x, x, x, x, x, x, x, x };
    var over_out: [1]*Tensor = undefined;
    try expectError(error.TensorUnsupported, launchPrecompiled(over_spec, &ins8, .{
        .grid = .{ 1, 1, 1 },
        .group = .{ 1, 1, 1 },
        .outs = &.{.{ .shape = &.{1}, .dtype = .float32 }},
    }, &over_out));
    try expectError(error.TensorShape, launchPrecompiled(direct_spec, &.{x}, .{
        .grid = .{ 0, 1, 1 },
        .group = .{ 1, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &over_out));
    try expectError(error.TensorShape, launchPrecompiledInPlace(direct_spec, &.{x}, .{ 4, 1, 1 }, .{ -1, 1, 1 }, &dsts));
    var empty_outs: [0]*Tensor = .{};
    try expectError(error.TensorShape, launchPrecompiledInto(direct_spec, &.{x}, .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, &empty_outs, dst));
    try expectError(error.TensorShape, launchPrecompiledCounted(direct_spec, &.{x}, .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } }, &empty_outs));

    // Duplicate FC slot indices are rejected; unsorted FC slices canonicalize to the exact same hash key (zero new PSOs).
    const dup_ints = [_]metal.IntConstant{ .{ .index = 0, .value = 1 }, .{ .index = 0, .value = 2 } };
    try expectError(error.TensorShape, precompiledPipeline(.{ .fn_name = resolved.fnName(), .ints = &dup_ints }));
    const rev_flags = [_]metal.Flag{ .{ .index = 9, .value = true }, .{ .index = 2, .value = false } };
    const fwd_flags = [_]metal.Flag{ .{ .index = 2, .value = false }, .{ .index = 9, .value = true } };
    const rev_ints = [_]metal.IntConstant{ .{ .index = 7, .value = 11 }, .{ .index = 1, .value = 3 } };
    const fwd_ints = [_]metal.IntConstant{ .{ .index = 1, .value = 3 }, .{ .index = 7, .value = 11 } };
    var cf1: [catalog.max_fc_bools]metal.Flag = undefined;
    var ci1: [catalog.max_fc_ints]metal.IntConstant = undefined;
    var cf2: [catalog.max_fc_bools]metal.Flag = undefined;
    var ci2: [catalog.max_fc_ints]metal.IntConstant = undefined;
    const c_rev = try canonicalizeFcs(&rev_flags, &rev_ints, &cf1, &ci1);
    const c_fwd = try canonicalizeFcs(&fwd_flags, &fwd_ints, &cf2, &ci2);
    var kbuf1: [256]u8 = undefined;
    var kbuf2: [256]u8 = undefined;
    try testing.expectEqualStrings(
        try formatPrecompiledHashKey(&kbuf1, "fn", c_fwd.flags, c_fwd.ints),
        try formatPrecompiledHashKey(&kbuf2, "fn", c_rev.flags, c_rev.ints),
    );
    const p_before_canon = mlx.engine.pipelinesMade().count;
    const p_from_resolved = try precompiledPipeline(spec);
    const p_from_direct = try precompiledPipeline(direct_spec);
    try testing.expectEqual(p_from_resolved.raw, p_from_direct.raw);
    try testing.expectEqual(p_before_canon, mlx.engine.pipelinesMade().count);

    // 5. Cross-type FC slot collision (bool + int at the same index) must be rejected.
    const x_flags = [_]metal.Flag{.{ .index = 3, .value = true }};
    const x_ints = [_]metal.IntConstant{.{ .index = 3, .value = 7 }};
    try expectError(error.TensorShape, canonicalizeFcs(&x_flags, &x_ints, &cf1, &ci1));
    try expectError(error.TensorShape, precompiledPipeline(.{ .fn_name = resolved.fnName(), .flags = &x_flags, .ints = &x_ints }));

    // 6. launchPrecompiledInto with `into == null` binds output 0 disjointly (`lev_whole == 0`, unlike `.fresh`),
    //    so a follow-up `into` write shares the buffer cleanly.
    var fresh_out: [1]*Tensor = undefined;
    try launchPrecompiled(direct_spec, &.{x}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &fresh_out);
    defer core.release(fresh_out[0]);
    try testing.expect(fresh_out[0].store.lev_write > 0);
    try testing.expectEqual(fresh_out[0].store.lev_write, fresh_out[0].store.lev_whole);

    var dj_out: [1]*Tensor = undefined;
    try launchPrecompiledInto(direct_spec, &.{x}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &dj_out, null);
    defer core.release(dj_out[0]);
    try testing.expect(dj_out[0].store.lev_write > 0);
    try testing.expectEqual(@as(u32, 0), dj_out[0].store.lev_whole);
    try testing.expectEqual([4]f32{ 174, 175, 176, 177 }, std.mem.bytesAsSlice(f32, try core.hostBytes(dj_out[0]))[0..4].*);
    const x2 = try floats(&.{ 10, 20, 30, 40 });
    defer core.release(x2);
    var into_out: [1]*Tensor = undefined;
    try launchPrecompiledInto(direct_spec, &.{x2}, .{
        .grid = .{ 4, 1, 1 },
        .group = .{ 4, 1, 1 },
        .outs = &.{.{ .shape = &.{4}, .dtype = .float32 }},
    }, &into_out, dj_out[0]);
    defer core.release(into_out[0]);
    try testing.expect(into_out[0].store.lev_write > 0);
    try testing.expectEqual(@as(u32, 0), into_out[0].store.lev_whole);
    try testing.expectEqual([4]f32{ 183, 193, 203, 213 }, std.mem.bytesAsSlice(f32, try core.hostBytes(into_out[0]))[0..4].*);

    // 7. launch/launchInPlace reject non-positive grid dims and launchInto/launchCounted reject 0-output defs.
    var bad_cfg: Config = .{ .grid = .{ 0, 1, 1 }, .group = .{ 1, 1, 1 } };
    try bad_cfg.addOutput(&.{4}, .float32);
    try bad_cfg.addTemplate("K", .{ .int = 173 });
    try expectError(error.TensorShape, launch(pre_def, &.{x}, &bad_cfg, &over_out));
    try expectError(error.TensorShape, launchInPlace(pre_def, &.{x}, &bad_cfg, &dsts));
    bad_cfg.grid = .{ -4, 1, 1 };
    try expectError(error.TensorShape, launch(pre_def, &.{x}, &bad_cfg, &over_out));
    try expectError(error.TensorShape, launchInPlace(pre_def, &.{x}, &bad_cfg, &dsts));
    const zero_out_def = try Def.createPrecompiled("sushi_test_zero_out_guard", &.{"x"}, &.{}, &.{}, true);
    var zero_out_cfg: Config = .{ .grid = .{ 1, 1, 1 }, .group = .{ 1, 1, 1 } };
    try expectError(error.TensorShape, launchInto(zero_out_def, &.{x}, &zero_out_cfg, &empty_outs, dst));
    try expectError(error.TensorShape, launchCounted(zero_out_def, &.{x}, &zero_out_cfg, &empty_outs));
}

test "kernel: launchInPlace and launchPrecompiledInPlace refuse non-sole persistent store inside active arena without escaping" {
    try mlx.requireGpu();
    const def = try Def.createPrecompiled("sushi_test_add", &.{"x"}, &.{"out"}, &.{.{ true, false, false }}, true);
    defer def.destroy();
    var resolved: catalog.Resolved = .{};
    const rt_in = [_]catalog.RuntimeInput{.{ .name = "x", .dtype = .float32 }};
    const rt_targs = [_]catalog.RuntimeTarg{.{ .name = "K", .value = .{ .int = 173 } }};
    try testing.expect(catalog.resolve("sushi_test_add", &rt_in, &.{.float32}, &rt_targs, &resolved));
    var flags_buf: [catalog.max_fc_bools]metal.Flag = undefined;
    var ints_buf: [catalog.max_fc_ints]metal.IntConstant = undefined;
    const pre_spec = Precompiled.fromResolved(&resolved, &flags_buf, &ints_buf, true);

    const owner_vals = [_]f32{ 1, 2, 3, 4 };
    const owner = try core.fromHost(std.mem.sliceAsBytes(&owner_vals), .float32, &.{4});
    defer core.release(owner);
    const alias = try core.share(owner);
    defer core.release(alias);
    try testing.expect(owner.store.origin == .pool);
    const orig_store = owner.store;

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    try core.beginWide();
    errdefer core.abortWide();
    {
        const x_vals = [_]f32{ 5, 6, 7, 8 };
        const x = try core.fromHost(std.mem.sliceAsBytes(&x_vals), .float32, &.{4});
        defer core.release(x);
        var cfg: Config = .{};
        try oneOutput(&cfg, 4);
        try cfg.addTemplate("K", .{ .int = 173 });
        var dsts = [_]*Tensor{owner};
        try expectError(error.PlanEscape, launchInPlace(def, &.{x}, &cfg, &dsts));
        _ = core.takeRefusal();
        try expectError(error.PlanEscape, launchPrecompiledInPlace(pre_spec, &.{x}, .{ 4, 1, 1 }, .{ 4, 1, 1 }, &dsts));
        _ = core.takeRefusal();
    }
    try core.endWide();

    try testing.expectEqual(orig_store, owner.store);
    try testing.expect(owner.store.origin == .pool);
    try testing.expect(!owner.store.escaped);
    const sum = try ops.binary(.add, owner, owner);
    defer core.release(sum);
    try core.sync();
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(sum)));
    try testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, got);
}
