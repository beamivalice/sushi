//! Evaluation with Jinja2's meaning: a for-loop iteration and a macro call are scopes of their own (only a
//! `namespace` carries state out), an `if` is not; attribute and item lookup as the sandboxed environment does it;
//! undefined values print nothing and fail when used.
const std = @import("std");
const ast = @import("ast.zig");
const value = @import("value.zig");
const builtins = @import("builtins.zig");

const Allocator = std.mem.Allocator;
const Value = value.Value;
const Str = value.Str;
const Expr = ast.Expr;
const Node = ast.Node;
pub const Failure = value.Failure;

pub const Frame = struct {
    vars: std.StringHashMapUnmanaged(Value) = .empty,
    parent: ?*Frame,
};

/// What one render may spend; past any of them it fails with `TemplateRuntime`.
pub const Limits = struct {
    /// Statements, loop iterations and macro calls.
    max_steps: u64 = 20_000_000,
    /// The largest string a render may build, the output included.
    max_string: usize = 256 << 20,
    /// Every byte the render allocates (parse, values, strings, scopes), added up.
    max_memory: usize = 1 << 30,
    max_call_depth: usize = 100,
    /// Native stack a render may use below its entry. Nesting and call depth multiply, so only a budget on the stack
    /// itself bounds them jointly; 4 MiB leaves the 8 MiB main thread (CLI, kld) its headroom.
    max_stack: usize = 4 << 20,
};

/// An allocator that refuses to hand out more than `limit` bytes in all, and records that it refused. It never
/// frees and never moves: a value may hold a slice of a list another value grows (a for loop over a list its body
/// appends to), so everything a render allocated stays where it is until the caller frees `child` whole.
pub const Budget = struct {
    child: Allocator,
    limit: usize,
    used: usize = 0,
    exceeded: bool = false,

    pub fn allocator(self: *Budget) Allocator {
        @setRuntimeSafety(true);
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };

    fn fits(self: *Budget, n: usize) bool {
        @setRuntimeSafety(true);
        if (n <= self.limit - self.used) return true;
        self.exceeded = true;
        return false;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        @setRuntimeSafety(true);
        const self: *Budget = @ptrCast(@alignCast(ctx));
        if (!self.fits(len)) return null;
        const p = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.used += len;
        return p;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        @setRuntimeSafety(true);
        const self: *Budget = @ptrCast(@alignCast(ctx));
        const grow = new_len -| memory.len;
        if (!self.fits(grow)) return false;
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.used += grow;
        return true;
    }

    /// In place only: a remap that moves would free the old place.
    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        @setRuntimeSafety(true);
        return if (resize(ctx, memory, alignment, new_len, ret_addr)) memory.ptr else null;
    }

    fn free(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize) void {
        @setRuntimeSafety(true);
    }
};

pub const Kw = struct {
    name: []const u8,
    value: Value,
    /// Full string with byte origins for keyword names (`.template` for literal `k=v`, preserved from `**mapping`).
    key: Str,

    pub fn named(name: []const u8, v: Value) Kw {
        @setRuntimeSafety(true);
        return .{ .name = name, .value = v, .key = .{ .bytes = name } };
    }

    pub fn fromKey(key: Str, v: Value) Kw {
        @setRuntimeSafety(true);
        return .{ .name = key.bytes, .value = v, .key = key };
    }
};

const Flow = enum { normal, break_, continue_ };

pub const Renderer = struct {
    arena: Allocator,
    limits: Limits,
    out: *value.Builder,
    /// The step budget: `limits.max_steps`, shared with the value walks.
    meter: value.Meter,
    /// The frame address where the render began; the stack grows down from it.
    stack_base: usize,
    call_depth: usize = 0,
    /// The offset of the node being evaluated, and the first failure's message.
    pos: u32 = 0,
    message: ?[]const u8 = null,
    fail_pos: u32 = 0,
    /// The largest string charged so far, for `Usage`.
    largest_string: usize = 0,
    /// When set, `strftime_now` formats this UTC timestamp instead of the local wall clock.
    now_unix: ?i64 = null,
    /// The builder of the last string a concatenation made, while nothing has taken it (`textAfter`).
    tail: value.Builder = .{},

    pub fn fail(self: *Renderer, comptime fmt: []const u8, args: anytype) Failure {
        @setRuntimeSafety(true);
        if (self.message == null) {
            self.message = try std.fmt.allocPrint(self.arena, fmt, args);
            self.fail_pos = self.pos;
        }
        return error.TemplateRuntime;
    }

    pub fn raise(self: *Renderer, text: []const u8) Failure {
        @setRuntimeSafety(true);
        if (self.message == null) {
            self.message = text;
            self.fail_pos = self.pos;
        }
        return error.TemplateRaised;
    }

    /// Refuses a string of `n` bytes about to be built past `max_string`, before it is allocated.
    pub fn charge(self: *Renderer, n: usize) Failure!void {
        @setRuntimeSafety(true);
        self.largest_string = @max(self.largest_string, n);
        if (n > self.limits.max_string) return self.fail("the render builds more text than its limit", .{});
    }

    /// One level deeper of a macro call or a filter a filter applies; the caller undoes it with
    /// `call_depth -= 1`.
    pub fn enterCall(self: *Renderer) Failure!void {
        @setRuntimeSafety(true);
        if (self.call_depth >= self.limits.max_call_depth) return self.fail("calls nest deeper than {d}", .{self.limits.max_call_depth});
        self.call_depth += 1;
    }

    /// Every recursion of the render passes `exec` or `eval`; past `max_stack` below the entry it fails by name.
    fn stackCheck(self: *Renderer) Failure!void {
        @setRuntimeSafety(true);
        const used = self.stack_base -| @frameAddress();
        if (used > self.limits.max_stack) return self.fail("the render nests deeper than its stack allows", .{});
    }

    fn step(self: *Renderer) Failure!void {
        @setRuntimeSafety(true);
        return self.tick(1);
    }

    /// `n` steps of work.
    pub fn tick(self: *Renderer, n: u64) Failure!void {
        @setRuntimeSafety(true);
        self.meter.tick(n) catch |e| return self.named(e);
    }

    /// The work of a pass over `bytes` bytes: one step per 64.
    pub fn scan(self: *Renderer, bytes: usize) Failure!void {
        @setRuntimeSafety(true);
        return self.tick(bytes / 64 + 1);
    }

    pub fn write(self: *Renderer, text: Str) Failure!void {
        @setRuntimeSafety(true);
        try self.charge(text.bytes.len);
        if (self.out.bytes.items.len + text.bytes.len > self.limits.max_string) return self.fail("the render builds more text than its limit", .{});
        try self.out.append(self.arena, text);
    }

    /// A builder that starts with `head`. The render arena frees nothing, so copying `head` on every `x = x ~ y`
    /// of a loop would make the render's memory quadratic in the loop's length. When `head` is the last string a
    /// concatenation made, this takes that string's builder instead: `head` keeps seeing only its own bytes, its
    /// runs are sealed, and a second concatenation onto `head` copies, because the builder is gone.
    pub fn textAfter(self: *Renderer, head: Str) error{OutOfMemory}!value.Builder {
        @setRuntimeSafety(true);
        const t = self.tail.str();
        if (head.bytes.len > 0 and head.bytes.ptr == t.bytes.ptr and head.bytes.len == t.bytes.len and
            head.origin == t.origin and head.runs.len == t.runs.len and (head.runs.len == 0 or head.runs.ptr == t.runs.ptr))
        {
            var b = self.tail;
            self.tail = .{};
            b.sealed = head.runs.len;
            b.keep_old = true;
            return b;
        }
        var b: value.Builder = .{ .keep_old = true };
        try b.append(self.arena, head);
        return b;
    }

    pub fn newList(self: *Renderer, items: []const Value, kind: value.List.Kind) Failure!Value {
        @setRuntimeSafety(true);
        const l = try self.arena.create(value.List);
        l.* = .{ .kind = kind };
        try l.items.appendSlice(self.arena, items);
        return .{ .list = l };
    }

    /// A list over `items`, which it takes without a copy.
    pub fn ownList(self: *Renderer, items: []Value, kind: value.List.Kind) Failure!Value {
        @setRuntimeSafety(true);
        const l = try self.arena.create(value.List);
        l.* = .{ .kind = kind, .items = .fromOwnedSlice(items) };
        return .{ .list = l };
    }

    /// Python `str(v)`, its bytes taking the strictest origin of the strings in `v`.
    pub fn toText(self: *Renderer, v: Value) Failure!Str {
        @setRuntimeSafety(true);
        if (v.strOf()) |s| return s;
        return .{ .bytes = try self.toStr(v), .origin = try self.origin(v) };
    }

    /// The strictest origin of a string in `v` (`value.originIn`), metered.
    pub fn origin(self: *Renderer, v: Value) Failure!value.Origin {
        @setRuntimeSafety(true);
        return value.originIn(&self.meter, v, 0) catch |e| self.named(e);
    }

    /// Python `str(v)` as a new string.
    pub fn toStr(self: *Renderer, v: Value) Failure![]const u8 {
        @setRuntimeSafety(true);
        if (v.str()) |s| return s;
        var buf = std.ArrayList(u8).empty;
        value.writeStr(&self.meter, &buf, self.arena, v, 0) catch |e| return self.named(e);
        try self.charge(buf.items.len);
        return buf.items;
    }

    /// Python's TypeError for a key it cannot hash.
    pub fn hashable(self: *Renderer, key: Value) Failure!void {
        @setRuntimeSafety(true);
        if (value.unhashable(&self.meter, key, 0) catch |e| return self.named(e)) |t| return self.fail("unhashable type: '{s}'", .{t});
    }

    /// A bare failure from a value walk, named for why it stopped (`Meter.why`); any other failure as it is.
    pub fn named(self: *Renderer, e: Failure) Failure {
        @setRuntimeSafety(true);
        if (e != error.TemplateRuntime) return e;
        const why = self.meter.take() orelse return e;
        return switch (why) {
            .steps => self.fail("the render takes more than {d} steps", .{self.limits.max_steps}),
            .depth => self.fail("the values nest deeper than {d}", .{value.max_depth}),
            .order => |t| self.fail("'<' not supported between instances of '{s}' and '{s}'", .{ t[0], t[1] }),
            .nan => self.fail("sort: a NaN cannot be ordered", .{}),
            .print => |kind| self.fail("a {s} cannot be printed: Python prints it with its address", .{kind}),
            .json => |t| self.fail("tojson: a value of type '{s}' is not JSON serializable", .{t}),
            .text => self.fail("the render builds more text than its limit", .{}),
            .range => self.fail("a range past 128 bits cannot be printed", .{}),
        };
    }

    // ── Statements ──

    pub fn renderBody(self: *Renderer, nodes: []const Node, frame: *Frame) Failure!Flow {
        @setRuntimeSafety(true);
        for (nodes) |*node| {
            const flow = try self.exec(node, frame);
            if (flow != .normal) return flow;
        }
        return .normal;
    }

    /// The body rendered into its own string.
    /// What `nodes` write, and how they ended: a `break` or `continue` leaves the enclosing loop's step, as in
    /// Python, where the captured text is then never assigned or written.
    fn capture(self: *Renderer, nodes: []const Node, frame: *Frame) Failure!struct { Str, Flow } {
        @setRuntimeSafety(true);
        var buf: value.Builder = .{};
        const saved = self.out;
        self.out = &buf;
        defer self.out = saved;
        const flow = try self.renderBody(nodes, frame);
        return .{ buf.str(), flow };
    }

    fn exec(self: *Renderer, node: *const Node, frame: *Frame) Failure!Flow {
        @setRuntimeSafety(true);
        value.noteStack();
        try self.step();
        self.pos = node.pos;
        try self.stackCheck();
        switch (node.kind) {
            .data => |text| try self.write(.{ .bytes = text }),
            .output => |e| try self.write(try self.toText(try self.eval(e, frame))),
            .if_ => |s| {
                for (s.branches) |b| if (value.truthy(try self.eval(b.test_, frame))) return self.renderBody(b.body, frame);
                return self.renderBody(s.else_, frame);
            },
            .for_ => |s| return self.forLoop(s, frame),
            .set => |s| try self.assign(s.target, try self.eval(s.value, frame), frame),
            .set_block => |s| {
                const text, const flow = try self.capture(s.body, try self.bodyFrame(.set_block, frame));
                if (flow != .normal) return flow;
                var v: Value = .{ .string = text };
                if (s.filter) |f| v = try self.evalFilter(f, v, frame);
                try self.assign(s.target, v, frame);
            },
            .macro => |m| try frame.vars.put(self.arena, m.name, try self.macroValue(m, frame, false)),
            .call_block => |s| {
                const caller = try self.macroValue(s.caller, frame, true);
                const v = try self.evalCall(s.call, frame, caller);
                try self.write(try self.toText(v));
            },
            .filter_block => |s| {
                const text, const flow = try self.capture(s.body, try self.bodyFrame(.filter_block, frame));
                if (flow != .normal) return flow;
                const body: Value = .{ .string = text };
                const v = try self.evalFilter(s.filter, body, frame);
                // Jinja2 joins a filter block's result into the output as it is, which Python refuses for all but text.
                if (v.strOf() == null) return self.fail("a filter block gives '{s}', which joins the output only as text", .{value.typeName(v)});
                try self.write(try self.toText(v));
            },
            .generation => |body| return self.renderBody(body, try self.bodyFrame(.generation, frame)),
            .break_ => return .break_,
            .continue_ => return .continue_,
        }
        return .normal;
    }

    /// The frame a body of `kind` runs in (`ast.bodyOf`): `frame` itself, or a child of it, in the arena since a macro
    /// the body defines may outlive it.
    fn bodyFrame(self: *Renderer, comptime kind: std.meta.Tag(Node.Kind), frame: *Frame) Failure!*Frame {
        @setRuntimeSafety(true);
        if (comptime ast.bodyOf(kind) == .inline_) return frame;
        const child = try self.arena.create(Frame);
        child.* = .{ .parent = frame };
        return child;
    }

    fn macroValue(self: *Renderer, m: *const ast.Macro, frame: *Frame, is_caller: bool) Failure!Value {
        @setRuntimeSafety(true);
        const mv = try self.arena.create(value.Macro);
        mv.* = .{ .node = m, .closure = frame, .is_caller = is_caller };
        return .{ .macro = mv };
    }

    fn forLoop(self: *Renderer, s: anytype, frame: *Frame) Failure!Flow {
        @setRuntimeSafety(true);
        if (s.filter == null) if (try self.lazyRange(s.iter, frame)) |range| return self.walk(s, frame, try self.newLoop(&.{}, range));
        const iterable = try self.eval(s.iter, frame);
        if (iterable == .list and iterable.list.isIterator()) {
            const src = try self.arena.create(LoopSource);
            src.* = .{ .r = self, .source = iterable.list };
            if (s.filter) |f| {
                const scope = try self.arena.create(Frame);
                scope.* = .{ .parent = frame };
                src.filter = .{ .expr = f, .target = s.target, .scope = scope };
            }
            const loop = try self.newLoop(&.{}, null);
            loop.rest = .{ .ctx = src, .next = LoopSource.next };
            return self.walk(s, frame, loop);
        }
        const all = try self.walkable(iterable);
        var items = all;
        if (s.filter) |f| {
            const scope = try self.arena.create(Frame);
            scope.* = .{ .parent = frame };
            var kept = std.ArrayList(Value).empty;
            for (all) |item| {
                try self.step();
                scope.vars.clearRetainingCapacity();
                try self.assign(s.target, item, scope);
                if (value.truthy(try self.eval(f, scope))) try kept.append(self.arena, item);
            }
            items = kept.items;
        }
        return self.walk(s, frame, try self.newLoop(items, null));
    }

    fn newLoop(self: *Renderer, items: []const Value, range: ?value.Loop.Range) Failure!*value.Loop {
        @setRuntimeSafety(true);
        const loop = try self.arena.create(value.Loop);
        loop.* = .{ .index0 = 0, .items = items, .range = range };
        return loop;
    }

    /// A loop over an iterator: each item it takes is read from the iterator then, through the loop's filter,
    /// so the loop and anything its body reads share one place in the iterator.
    const LoopSource = struct {
        r: *Renderer,
        source: *value.List,
        taken: std.ArrayListUnmanaged(Value) = .empty,
        filter: ?struct { expr: *const Expr, target: ast.Target, scope: *Frame } = null,

        fn next(ctx: *anyopaque, loop: *value.Loop) Failure!bool {
            @setRuntimeSafety(true);
            const self: *LoopSource = @ptrCast(@alignCast(ctx));
            while (try builtins.nextItem(self.r, self.source)) |item| {
                if (self.filter) |f| {
                    try self.r.step();
                    f.scope.vars.clearRetainingCapacity();
                    try self.r.assign(f.target, item, f.scope);
                    if (!value.truthy(try self.r.eval(f.expr, f.scope))) continue;
                }
                try self.taken.append(self.r.arena, item);
                loop.items = self.taken.items;
                return true;
            }
            loop.rest = null;
            return false;
        }
    };

    /// The bounds of a loop's iterable when it is a call of the global `range`, null for any other.
    fn lazyRange(self: *Renderer, iter: *const Expr, frame: *Frame) Failure!?value.Loop.Range {
        @setRuntimeSafety(true);
        if (iter.kind != .call) return null;
        const c = iter.kind.call;
        if (c.callee.kind != .name or !std.mem.eql(u8, c.callee.kind.name, "range")) return null;
        const callee = try self.eval(c.callee, frame);
        if (callee != .function or callee.function.* != .global or callee.function.global != .range) return null;
        const args = try self.evalArgs(c.args, frame);
        self.pos = iter.pos;
        const b = try builtins.rangeOf(self, args.positional, args.keywords);
        return .{ .start = b.start, .step = b.stride, .len = b.len };
    }

    /// The iterations of a for loop over `loop`'s items, and its `else`.
    fn walk(self: *Renderer, s: anytype, frame: *Frame, loop: *value.Loop) Failure!Flow {
        @setRuntimeSafety(true);
        // One scope and one `loop` serve every iteration, cleared between them: a loop costs no memory per
        // iteration, and a macro the body defines keeps a live frame (arena, not stack) after the loop.
        const scope = try self.arena.create(Frame);
        scope.* = .{ .parent = frame };
        // Jinja2 marks a loop iterated at the end of a body: `else` runs when no iteration got there, every one
        // left by `break` or `continue`, or there were none.
        var iterated = false;
        var i: usize = 0;
        while (try loop.has(i)) : (i += 1) {
            try self.step();
            scope.vars.clearRetainingCapacity();
            loop.index0 = i;
            try scope.vars.put(self.arena, "loop", .{ .loop = loop });
            try self.assign(s.target, loop.at(i), scope);
            switch (try self.renderBody(s.body, scope)) {
                .normal => iterated = true,
                .continue_ => {},
                .break_ => break,
            }
        }
        if (iterated) return .normal;
        // The else body is a scope of its own, as an iteration is.
        scope.vars.clearRetainingCapacity();
        return self.renderBody(s.else_, scope);
    }

    /// The items a for loop or a filter walks: a list's items, a dict's keys, a string's characters.
    /// Each item handed out is a step: whatever walks them is metered by the walk.
    pub fn iterate(self: *Renderer, v: Value) Failure![]const Value {
        @setRuntimeSafety(true);
        if (v == .list) try self.tick(v.list.items.items.len);
        return self.walkable(v);
    }

    /// The items of `v` as `iterate` gives them, a list's charged by whoever walks them (a for loop, a step per
    /// iteration, so one that breaks early pays only for what it walked); dict keys and characters, which are
    /// copied out here, are charged here.
    fn walkable(self: *Renderer, v: Value) Failure![]const Value {
        @setRuntimeSafety(true);
        switch (v) {
            .dict => |d| try self.tick(d.entries.items.len),
            .string, .markup => |s| try self.scan(s.bytes.len),
            else => {},
        }
        return switch (v) {
            .undefined => &.{},
            .list => |l| if (l.isIterator()) try self.drain(l) else l.items.items,
            .dict => |d| blk: {
                const keys = try self.arena.alloc(Value, d.entries.items.len);
                for (d.entries.items, keys) |e, *k| k.* = e.key;
                break :blk keys;
            },
            .string, .markup => |s| blk: {
                var chars = std.ArrayList(Value).empty;
                var it = value.codepoints(s.bytes);
                var at: usize = 0;
                // A string per character: a step each.
                while (it.nextCodepointSlice()) |c| : (at += c.len) {
                    try self.tick(1);
                    value.spend(1);
                    try chars.append(self.arena, .{ .string = try s.slice(self.arena, at, at + c.len) });
                }
                break :blk chars.items;
            },
            else => self.fail("'{s}' object is not iterable", .{value.typeName(v)}),
        };
    }

    /// Every item left in iterator `l`, taken from it.
    fn drain(self: *Renderer, l: *value.List) Failure![]const Value {
        @setRuntimeSafety(true);
        if (l.lazy == null) {
            const items = l.items.items;
            l.items = .empty;
            return items;
        }
        var out = std.ArrayList(Value).empty;
        while (try builtins.nextItem(self, l)) |item| try out.append(self.arena, item);
        return out.items;
    }

    fn assign(self: *Renderer, target: ast.Target, v: Value, frame: *Frame) Failure!void {
        @setRuntimeSafety(true);
        switch (target) {
            .name => |n| try frame.vars.put(self.arena, n, v),
            .tuple => |targets| {
                const items = try self.iterate(v);
                if (items.len != targets.len) return self.fail("cannot unpack {d} values into {d} names", .{ items.len, targets.len });
                for (targets, items) |t, item| try self.assign(t, item, frame);
            },
            .attr => |a| {
                const ns = lookup(frame, a.namespace) orelse return self.fail("'{s}' is undefined", .{a.namespace});
                if (ns != .namespace) return self.fail("cannot assign attribute on non-namespace object", .{});
                try ns.namespace.put(&self.meter, self.arena, .plain(a.name), v);
            },
        }
    }

    fn lookup(frame: *Frame, name: []const u8) ?Value {
        @setRuntimeSafety(true);
        var f: ?*Frame = frame;
        while (f) |cur| : (f = cur.parent) if (cur.vars.get(name)) |v| return v;
        return null;
    }

    // ── Expressions ──

    pub fn eval(self: *Renderer, e: *const Expr, frame: *Frame) Failure!Value {
        @setRuntimeSafety(true);
        value.noteStack();
        self.pos = e.pos;
        try self.stackCheck();
        return switch (e.kind) {
            .none => .none,
            .boolean => |b| .{ .boolean = b },
            .int => |i| .{ .int = i },
            .bigint => |t| .{ .bigint = t },
            .float => |f| .{ .float = f },
            .string => |s| .plain(s),
            .name => |n| lookup(frame, n) orelse if (std.meta.stringToEnum(value.Global, n)) |g|
                try self.function(.{ .global = g })
            else
                .{ .undefined = n },
            .list, .tuple => |items| blk: {
                const vals = try self.arena.alloc(Value, items.len);
                for (items, vals) |item, *v| v.* = try self.eval(item, frame);
                break :blk try self.newList(vals, if (e.kind == .tuple) .tuple else .list);
            },
            .dict => |pairs| blk: {
                const d = try self.arena.create(value.Dict);
                d.* = .{};
                for (pairs) |p| {
                    const k = try self.eval(p.key, frame);
                    try self.hashable(k);
                    try d.put(&self.meter, self.arena, k, try self.eval(p.value, frame));
                }
                break :blk .{ .dict = d };
            },
            .getattr => |g| try self.getAttr(try self.eval(g.obj, frame), g.name),
            .getitem => |g| blk: {
                const obj = try self.eval(g.obj, frame);
                break :blk try self.getItem(obj, try self.eval(g.key, frame));
            },
            .slice => |s| try self.evalSlice(s, frame),
            .call => try self.evalCall(e, frame, null),
            .filter => try self.evalFilter(e, null, frame),
            .@"test" => |t| blk: {
                const operand = try self.eval(t.operand, frame);
                const args = try self.evalArgs(t.args, frame);
                self.pos = e.pos;
                break :blk .{ .boolean = try builtins.applyTest(self, t.test_, operand, args.positional, args.keywords) };
            },
            .not_ => |x| .{ .boolean = !value.truthy(try self.eval(x, frame)) },
            .neg, .pos => |x| try self.unaryOp(try self.eval(x, frame), e.kind == .neg),
            .binary => |b| blk: {
                const l = try self.eval(b.left, frame);
                const r = try self.eval(b.right, frame);
                self.pos = e.pos;
                break :blk try builtins.binary(self, b.op, l, r);
            },
            .and_ => |b| blk: {
                const l = try self.eval(b.left, frame);
                break :blk if (!value.truthy(l)) l else try self.eval(b.right, frame);
            },
            .or_ => |b| blk: {
                const l = try self.eval(b.left, frame);
                break :blk if (value.truthy(l)) l else try self.eval(b.right, frame);
            },
            .concat => |parts| blk: {
                var buf: value.Builder = .{};
                for (parts, 0..) |p, i| {
                    const v = try self.eval(p, frame);
                    const s = try self.toText(v);
                    try self.scan(s.bytes.len);
                    try self.charge(buf.bytes.items.len +| s.bytes.len);
                    if (i == 0) buf = try self.textAfter(s) else try buf.append(self.arena, s);
                }
                self.tail = buf;
                break :blk .{ .string = buf.str() };
            },
            .compare => |c| try self.evalCompare(c, frame),
            .cond => |c| if (value.truthy(try self.eval(c.test_, frame)))
                try self.eval(c.yes, frame)
            else if (c.no) |no|
                try self.eval(no, frame)
            else
                .{ .undefined = "" },
        };
    }

    fn unaryOp(self: *Renderer, v: Value, negate: bool) Failure!Value {
        @setRuntimeSafety(true);
        return switch (v) {
            .boolean => |b| .{ .int = if (negate) -@as(i64, @intFromBool(b)) else @intFromBool(b) },
            // The one negation past 64 bits is exact: 2^63, a bigint as Python prints it.
            .int => |i| if (negate) (if (std.math.negate(i)) |n| .{ .int = n } else |_| value.integer("9223372036854775808")) else v,
            .float => |f| .{ .float = if (negate) -f else f },
            .bigint => |t| if (!negate) v else value.integer(if (t[0] == '-') t[1..] else try std.fmt.allocPrint(self.arena, "-{s}", .{t})),
            .undefined => |n| self.fail("'{s}' is undefined", .{n}),
            else => self.fail("bad operand type for unary {s}: '{s}'", .{ if (negate) "-" else "+", value.typeName(v) }),
        };
    }

    fn evalCompare(self: *Renderer, c: anytype, frame: *Frame) Failure!Value {
        @setRuntimeSafety(true);
        var left = try self.eval(c.first, frame);
        for (c.ops) |op| {
            const right = try self.eval(op.expr, frame);
            const ok = switch (op.op) {
                .eq => value.eql(&self.meter, left, right, 0) catch |e| return self.named(e),
                .ne => !(value.eql(&self.meter, left, right, 0) catch |e| return self.named(e)),
                .in => try builtins.contains(self, right, left),
                .notin => !try builtins.contains(self, right, left),
                else => blk: {
                    const o = (value.order(&self.meter, left, right, 0) catch |e| return self.named(e)) orelse break :blk false;
                    break :blk switch (op.op) {
                        .lt => o == .lt,
                        .lteq => o != .gt,
                        .gt => o == .gt,
                        .gteq => o != .lt,
                        else => unreachable,
                    };
                },
            };
            if (!ok) return .{ .boolean = false };
            left = right;
        }
        return .{ .boolean = true };
    }

    pub const EvaluatedArgs = struct { positional: []const Value, keywords: []const Kw };

    fn evalArgs(self: *Renderer, args: ast.Args, frame: *Frame) Failure!EvaluatedArgs {
        @setRuntimeSafety(true);
        const has_star = for (args.positional) |a| {
            if (a.star) break true;
        } else false;
        const has_kwstar = for (args.keywords) |k| {
            if (k == .star) break true;
        } else false;
        if (!has_star and !has_kwstar) {
            const pos = try self.arena.alloc(Value, args.positional.len);
            for (args.positional, pos) |a, *v| v.* = try self.eval(a.expr, frame);
            const kws = try self.arena.alloc(Kw, args.keywords.len);
            for (args.keywords, kws) |k, *v| v.* = .named(k.named.name, try self.eval(k.named.value, frame));
            return .{ .positional = pos, .keywords = kws };
        }
        var pos = std.ArrayList(Value).empty;
        for (args.positional) |a| {
            const v = try self.eval(a.expr, frame);
            if (a.star) {
                try pos.appendSlice(self.arena, try self.iterate(v));
            } else {
                try pos.append(self.arena, v);
            }
        }
        var kws = std.ArrayList(Kw).empty;
        var seen_kw = std.StringHashMapUnmanaged(void).empty;
        for (args.keywords) |k| switch (k) {
            .named => |kw| {
                const v = try self.eval(kw.value, frame);
                if (has_kwstar) {
                    try self.scan(kw.name.len);
                    const gop = try seen_kw.getOrPut(self.arena, kw.name);
                    if (gop.found_existing) return self.fail("got multiple values for keyword argument '{s}'", .{kw.name});
                }
                try kws.append(self.arena, .named(kw.name, v));
            },
            .star => |expr| {
                const mapping = try self.eval(expr, frame);
                if (mapping != .dict) return self.fail("argument after ** must be a mapping, not {s}", .{value.typeName(mapping)});
                for (mapping.dict.entries.items) |e| {
                    try self.tick(1);
                    const key_str = e.key.strOf() orelse return self.fail("keywords must be strings", .{});
                    const name = key_str.bytes;
                    try self.scan(name.len);
                    const gop = try seen_kw.getOrPut(self.arena, name);
                    if (gop.found_existing) return self.fail("got multiple values for keyword argument '{s}'", .{name});
                    try kws.append(self.arena, .fromKey(key_str, e.value));
                }
            },
        };
        return .{ .positional = pos.items, .keywords = kws.items };
    }

    /// A filter node, its innermost operand replaced by `operand` when the node has none (a filter block or a
    /// filtered `set` block).
    fn evalFilter(self: *Renderer, e: *const Expr, operand: ?Value, frame: *Frame) Failure!Value {
        @setRuntimeSafety(true);
        const f = e.kind.filter;
        const input = if (f.operand) |o| (if (o.kind == .filter) try self.evalFilter(o, operand, frame) else try self.eval(o, frame)) else operand.?;
        const args = try self.evalArgs(f.args, frame);
        self.pos = e.pos;
        return builtins.applyFilter(self, f.filter, input, args.positional, args.keywords);
    }

    fn evalCall(self: *Renderer, e: *const Expr, frame: *Frame, caller: ?Value) Failure!Value {
        @setRuntimeSafety(true);
        const c = e.kind.call;
        const callee = try self.eval(c.callee, frame);
        var args = try self.evalArgs(c.args, frame);
        self.pos = e.pos;
        if (caller) |cv| {
            for (args.keywords) |kw| {
                if (std.mem.eql(u8, kw.name, "caller")) {
                    return switch (callee) {
                        .macro => |m| self.fail("macro '{s}' was invoked with two values for the special caller argument", .{m.node.name}),
                        else => self.fail("got multiple values for keyword argument 'caller'", .{}),
                    };
                }
            }
            const kws = try self.arena.alloc(Kw, args.keywords.len + 1);
            @memcpy(kws[0..args.keywords.len], args.keywords);
            kws[args.keywords.len] = .named("caller", cv);
            args.keywords = kws;
        }
        return self.call(callee, args.positional, args.keywords);
    }

    pub fn call(self: *Renderer, callee: Value, args: []const Value, kws: []const Kw) Failure!Value {
        @setRuntimeSafety(true);
        return switch (callee) {
            .macro => |m| self.callMacro(m, args, kws),
            .function => |f| builtins.callFunction(self, f.*, args, kws),
            .undefined => |n| self.fail("'{s}' is undefined", .{n}),
            else => self.fail("'{s}' object is not callable", .{value.typeName(callee)}),
        };
    }

    fn callMacro(self: *Renderer, m: *const value.Macro, args: []const Value, kws: []const Kw) Failure!Value {
        @setRuntimeSafety(true);
        try self.step();
        try self.enterCall();
        defer self.call_depth -= 1;
        const node = m.node;
        const reads = node.reads;
        if (args.len > node.params.len and !reads.varargs) return self.fail("macro '{s}' takes not more than {d} argument(s)", .{ node.name, node.params.len });
        // In the arena: a macro defined in this body may outlive the call.
        const scope = try self.arena.create(Frame);
        scope.* = .{ .parent = @ptrCast(@alignCast(m.closure)) };
        for (node.params, 0..) |p, i| if (i < args.len) try scope.vars.put(self.arena, p.name, args[i]);
        const extra = try self.arena.create(value.Dict);
        extra.* = .{};
        var saw_caller_kw = false;
        for (kws) |kw| {
            const index = for (node.params, 0..) |p, i| {
                if (std.mem.eql(u8, p.name, kw.name)) break i;
            } else null;
            if (index) |i| {
                if (i < args.len or scope.vars.contains(kw.name)) return self.fail("macro '{s}' got multiple values for argument '{s}'", .{ node.name, kw.name });
                try scope.vars.put(self.arena, kw.name, kw.value);
            } else if (std.mem.eql(u8, kw.name, "caller") and !m.is_caller and reads.caller) {
                if (scope.vars.contains("caller")) return self.fail("macro '{s}' was invoked with two values for the special caller argument", .{node.name});
                try scope.vars.put(self.arena, "caller", kw.value);
            } else if (reads.kwargs) {
                if (std.mem.eql(u8, kw.name, "caller") and !m.is_caller) {
                    if (saw_caller_kw) return self.fail("macro '{s}' was invoked with two values for the special caller argument", .{node.name});
                    saw_caller_kw = true;
                }
                if ((try extra.get(&self.meter, .{ .string = kw.key })) != null) {
                    return self.fail("macro '{s}' got multiple values for keyword argument '{s}'", .{ node.name, kw.name });
                }
                try extra.put(&self.meter, self.arena, .{ .string = kw.key }, kw.value);
            } else if (std.mem.eql(u8, kw.name, "caller") and !m.is_caller) {
                return self.fail("macro '{s}' was invoked with two values for the special caller argument", .{node.name});
            } else return self.fail("macro '{s}' takes no keyword argument '{s}'", .{ node.name, kw.name });
        }
        if (reads.varargs) try scope.vars.put(self.arena, "varargs", try self.newList(args[@min(args.len, node.params.len)..], .tuple));
        if (reads.kwargs) try scope.vars.put(self.arena, "kwargs", .{ .dict = extra });
        // A default is evaluated in the macro's own scope, as Jinja2 does: a parameter it names is the call's
        // value, or undefined when the call gave none and no earlier default set it.
        const given = try self.arena.alloc(bool, node.params.len);
        for (node.params, given) |p, *g| {
            g.* = scope.vars.contains(p.name);
            if (!g.*) try scope.vars.put(self.arena, p.name, .{ .undefined = p.name });
        }
        for (node.params, given) |p, g| if (!g) {
            if (p.default) |d| try scope.vars.put(self.arena, p.name, try self.eval(d, scope));
        };
        const text, _ = try self.capture(node.body, scope);
        return .{ .string = text };
    }

    pub fn function(self: *Renderer, f: value.Function) Failure!Value {
        @setRuntimeSafety(true);
        const p = try self.arena.create(value.Function);
        p.* = f;
        return .{ .function = p };
    }

    // ── Lookup, as Jinja2's sandboxed `getattr` and `getitem` ──

    pub fn getAttr(self: *Renderer, obj: Value, name: []const u8) Failure!Value {
        @setRuntimeSafety(true);
        switch (obj) {
            .undefined => |n| return self.fail("'{s}' is undefined", .{if (n.len > 0) n else "value"}),
            .loop => |l| return self.loopField(l, name),
            else => {},
        }
        if (try builtins.attribute(self, obj, name)) |v| return v;
        return switch (obj) {
            .dict, .namespace => |d| try d.getStr(&self.meter, name) orelse .{ .undefined = name },
            else => .{ .undefined = name },
        };
    }

    pub fn getItem(self: *Renderer, obj: Value, key: Value) Failure!Value {
        @setRuntimeSafety(true);
        switch (obj) {
            .undefined => |n| return self.fail("'{s}' is undefined", .{if (n.len > 0) n else "value"}),
            .list => |l| if (l.isSequence()) if (indexOf(key)) |i| {
                return if (wrapIndex(i, l.items.items.len)) |at| l.items.items[at] else .{ .undefined = "" };
            },
            .string, .markup => |s| if (indexOf(key)) |i| {
                try self.scan(s.bytes.len);
                const n = cpCount(s.bytes);
                const at = wrapIndex(i, n) orelse return .{ .undefined = "" };
                const c = cpSlice(s.bytes, at, at + 1);
                const from = @intFromPtr(c.ptr) - @intFromPtr(s.bytes.ptr);
                return .{ .string = try s.slice(self.arena, from, from + c.len) };
            },
            .dict => |d| if (try d.get(&self.meter, key)) |v| return v,
            else => {},
        }
        if (key.str()) |name| return self.getAttr(obj, name);
        return .{ .undefined = "" };
    }

    fn loopField(self: *Renderer, l: *value.Loop, name: []const u8) Failure!Value {
        @setRuntimeSafety(true);
        const i = l.index0;
        const Field = enum { index, index0, revindex, revindex0, first, last, length, previtem, nextitem, depth, depth0, cycle, changed };
        const field = std.meta.stringToEnum(Field, name) orelse return .{ .undefined = name };
        // Jinja2 takes the next item to answer `last` and `nextitem`, and every item left for the length.
        switch (field) {
            .revindex, .revindex0, .length => try l.takeAll(),
            else => {},
        }
        const n = l.len();
        return switch (field) {
            .index => .{ .int = @intCast(i + 1) },
            .index0 => .{ .int = @intCast(i) },
            .revindex => .{ .int = @intCast(n - i) },
            .revindex0 => .{ .int = @intCast(n - i - 1) },
            .first => .{ .boolean = i == 0 },
            .last => .{ .boolean = !try l.has(i + 1) },
            .length => .{ .int = @intCast(n) },
            .previtem => if (i > 0) l.at(i - 1) else .{ .undefined = "previtem" },
            .nextitem => if (try l.has(i + 1)) l.at(i + 1) else .{ .undefined = "nextitem" },
            .depth, .depth0, .cycle, .changed => self.fail("unsupported loop attribute 'loop.{s}'", .{name}),
        };
    }

    fn evalSlice(self: *Renderer, s: anytype, frame: *Frame) Failure!Value {
        @setRuntimeSafety(true);
        const obj = try self.eval(s.obj, frame);
        var bounds_ok = true;
        const start = if (s.start) |x| sliceBound(try self.eval(x, frame), &bounds_ok) else null;
        const stop = if (s.stop) |x| sliceBound(try self.eval(x, frame), &bounds_ok) else null;
        const step_v = if (s.step) |x| sliceBound(try self.eval(x, frame), &bounds_ok) else null;
        if (obj == .undefined) return self.fail("'{s}' is undefined", .{if (obj.undefined.len > 0) obj.undefined else "value"});
        // Jinja2 compiles a slice as Python's own subscript, not through the sandbox's getitem.
        const sliceable = switch (obj) {
            .list => |l| l.isSequence(),
            .string, .markup => true,
            else => false,
        };
        if (obj == .dict) return self.fail("a dict has no slice as a key", .{});
        if (!sliceable) return self.fail("'{s}' object is not subscriptable", .{value.typeName(obj)});
        if (!bounds_ok) return self.fail("slice indices must be integers or None or have an __index__ method", .{});
        const stride = step_v orelse 1;
        if (stride == 0) return self.fail("slice step cannot be zero", .{});
        switch (obj) {
            .list => |l| {
                const ij = sliceEnds(l.items.items.len, start, stop, stride);
                const count = sliceCount(ij, stride);
                try self.tick(count);
                value.spend(count);
                const out = try self.arena.alloc(Value, count);
                if (count > 0) {
                    const src = l.items.items;
                    if (stride == 1) {
                        @memcpy(out, src[@intCast(ij[0])..][0..count]);
                    } else if (stride == -1) {
                        const start_u: usize = @intCast(ij[0]);
                        for (out, 0..) |*v, k| v.* = src[start_u - k];
                    } else {
                        var cur: i128 = ij[0];
                        for (out) |*v| {
                            v.* = src[@intCast(cur)];
                            cur += stride;
                        }
                    }
                }
                const sliced = try self.newList(out, l.kind);
                // Python's compute_slice: the new range starts and stops at the old one's i-th and j-th steps.
                if (l.bounds) |b| {
                    if (rangeSlice(b.*, ij[0], ij[1], stride)) |nb| {
                        const p = try self.arena.create([3]i128);
                        p.* = nb;
                        sliced.list.bounds = p;
                    }
                }
                return sliced;
            },
            .string, .markup => |str| {
                if (stride == 1) {
                    try self.scan(str.bytes.len);
                    const byte_range = strSliceByteRange(str.bytes, start, stop);
                    const sliced: value.Str = if (byte_range[0] < byte_range[1])
                        try str.slice(self.arena, byte_range[0], byte_range[1])
                    else
                        .{ .bytes = "" };
                    return if (obj == .markup) .{ .markup = sliced } else .{ .string = sliced };
                }
                try self.scan(str.bytes.len);
                const picks = try sliceIndices(self.arena, cpCount(str.bytes), start, stop, stride);
                // A piece per pick, a step each; the code points walked are those from the first pick to the last.
                try self.tick(picks.len);
                var buf: value.Builder = .{};
                if (picks.len > 0) {
                    const lo = @min(picks[0], picks[picks.len - 1]);
                    const hi = @max(picks[0], picks[picks.len - 1]) + 1;
                    const bounds = try self.arena.alloc(usize, hi - lo + 1);
                    var at = cpByteOffset(str.bytes, lo);
                    bounds[0] = at;
                    for (1..hi - lo + 1) |k| {
                        if (at < str.bytes.len) {
                            at += 1;
                            while (at < str.bytes.len and str.bytes[at] & 0xC0 == 0x80) at += 1;
                        }
                        bounds[k] = at;
                    }
                    for (picks) |p| try buf.appendPart(self.arena, str, bounds[p - lo], bounds[p - lo + 1]);
                }
                return if (obj == .markup) .{ .markup = buf.str() } else .{ .string = buf.str() };
            },
            else => unreachable,
        }
    }
};

fn sliceBound(v: Value, ok: *bool) ?i64 {
    @setRuntimeSafety(true);
    return switch (v) {
        .none => null,
        .int => |i| i,
        .boolean => |b| @intFromBool(b),
        // Past 64 bits a bound is past either end of anything sliceable, as the i64 extreme is.
        .bigint => |t| if (t[0] == '-') std.math.minInt(i64) else std.math.maxInt(i64),
        else => {
            ok.* = false;
            return null;
        },
    };
}

fn indexOf(key: Value) ?i64 {
    @setRuntimeSafety(true);
    return switch (key) {
        .int => |i| i,
        .boolean => |b| @intFromBool(b),
        else => null,
    };
}

fn wrapIndex(i: i64, len: usize) ?usize {
    @setRuntimeSafety(true);
    const n: i64 = @intCast(len);
    const at = if (i < 0) i + n else i;
    return if (at >= 0 and at < n) @intCast(at) else null;
}

/// The indices Python's `seq[start:stop:step]` picks from a sequence of `len`.
/// Python's `slice(start, stop, step).indices(len)`: the first index and the end the walk stops at.
fn sliceEnds(len: usize, start: ?i64, stop: ?i64, step: i64) [2]i64 {
    @setRuntimeSafety(true);
    const n: i64 = @intCast(len);
    const clamp = struct {
        fn f(v: ?i64, default: i64, n_: i64, lo: i64, hi: i64) i64 {
            @setRuntimeSafety(true);
            // i128: a bound near the i64 edge plus the length must not overflow.
            var x: i128 = v orelse return default;
            if (x < 0) x += n_;
            return @intCast(@max(lo, @min(hi, x)));
        }
    }.f;
    if (step > 0) return .{ clamp(start, 0, n, 0, n), clamp(stop, n, n, 0, n) };
    return .{ clamp(start, n - 1, n, -1, n - 1), clamp(stop, -1, n, -1, n - 1) };
}

fn sliceCount(ij: [2]i64, stride: i64) usize {
    @setRuntimeSafety(true);
    if (stride > 0) {
        if (ij[0] >= ij[1]) return 0;
        const diff: i128 = @as(i128, ij[1]) - @as(i128, ij[0]);
        return @intCast(@divTrunc(diff - 1, stride) + 1);
    } else {
        if (ij[0] <= ij[1]) return 0;
        const diff: i128 = @as(i128, ij[0]) - @as(i128, ij[1]);
        const step_abs: i128 = -@as(i128, stride);
        return @intCast(@divTrunc(diff - 1, step_abs) + 1);
    }
}

fn strSliceByteRange(bytes: []const u8, start: ?i64, stop: ?i64) [2]usize {
    @setRuntimeSafety(true);
    const start_nonneg = start == null or start.? >= 0;
    const stop_nonneg = stop == null or stop.? >= 0;
    if (start_nonneg and stop_nonneg) {
        const max_cp: i64 = @intCast(bytes.len);
        const lo_cp: usize = if (start) |st| @intCast(@min(st, max_cp)) else 0;
        if (stop) |sp| {
            const hi_cp: usize = @intCast(@min(sp, max_cp));
            if (lo_cp >= hi_cp) return .{ 0, 0 };
            const byte_lo = cpByteOffset(bytes, lo_cp);
            if (byte_lo >= bytes.len) return .{ 0, 0 };
            const byte_hi = byte_lo + cpByteOffset(bytes[byte_lo..], hi_cp - lo_cp);
            value.spend(byte_hi / 64 + 1);
            return .{ byte_lo, byte_hi };
        }
        if (lo_cp == 0 and (bytes.len == 0 or bytes[0] & 0xC0 != 0x80)) return .{ 0, bytes.len };
        const byte_lo = cpByteOffset(bytes, lo_cp);
        value.spend(byte_lo / 64 + 1);
        return .{ byte_lo, bytes.len };
    }
    const cp_len = cpCount(bytes);
    const ij = sliceEnds(cp_len, start, stop, 1);
    if (ij[0] >= ij[1]) return .{ 0, 0 };
    const lo_cp: usize = @intCast(ij[0]);
    const hi_cp: usize = @intCast(ij[1]);
    const byte_lo = cpByteOffset(bytes, lo_cp);
    const byte_hi = if (hi_cp == cp_len) bytes.len else byte_lo + cpByteOffset(bytes[byte_lo..], hi_cp - lo_cp);
    return .{ byte_lo, byte_hi };
}

fn sliceIndices(arena: Allocator, len: usize, start: ?i64, stop: ?i64, step: i64) Failure![]const usize {
    @setRuntimeSafety(true);
    const ij = sliceEnds(len, start, stop, step);
    var out = std.ArrayList(usize).empty;
    defer value.spend(out.items.len);
    // i128: a step near the i64 edge must not overflow the index past the end.
    var i: i128 = ij[0];
    if (step > 0) {
        while (i < ij[1]) : (i += step) try out.append(arena, @intCast(i));
    } else {
        while (i > ij[1]) : (i += step) try out.append(arena, @intCast(i));
    }
    return out.items;
}

/// The bounds of `range(b)[i:j:k]`, or null when one passes what i128 holds.
fn rangeSlice(b: [3]i128, i: i64, j: i64, k: i64) ?[3]i128 {
    @setRuntimeSafety(true);
    const start = std.math.add(i128, b[0], std.math.mul(i128, i, b[2]) catch return null) catch return null;
    const stop = std.math.add(i128, b[0], std.math.mul(i128, j, b[2]) catch return null) catch return null;
    return .{ start, stop, std.math.mul(i128, b[2], k) catch return null };
}

pub fn cpCount(s: []const u8) usize {
    @setRuntimeSafety(true);
    value.spend(s.len / 64 + 1);
    var n: usize = 0;
    var i: usize = 0;
    if (s.len >= 16) {
        const I16 = @Vector(16, i8);
        const V16 = @Vector(16, u8);
        const min_lead: I16 = @splat(-64); // signed i8 >= -64 iff (b & 0xC0) != 0x80
        const ones: V16 = @splat(1);
        const zeros: V16 = @splat(0);
        // Accumulate up to 255 chunks in u8 lanes before widening to one horizontal sum.
        while (i + 16 <= s.len) {
            var acc: V16 = zeros;
            const batch_end = @min(s.len - (s.len - i) % 16, i + 255 * 16);
            while (i < batch_end) : (i += 16) {
                const v: I16 = @bitCast(s[i..][0..16].*);
                acc += @select(u8, v >= min_lead, ones, zeros);
            }
            n += @reduce(.Add, @as(@Vector(16, u16), acc));
        }
    }
    while (i < s.len) : (i += 1) {
        if (s[i] & 0xC0 != 0x80) n += 1;
    }
    return n;
}

/// Byte offset where code point `target` begins in `s`, or `s.len` when `s` holds fewer than `target + 1` code points.
fn cpByteOffset(s: []const u8, target: usize) usize {
    @setRuntimeSafety(true);
    var i: usize = 0;
    var n: usize = 0;
    if (s.len >= 16 and target >= 16) {
        const I16 = @Vector(16, i8);
        const min_lead: I16 = @splat(-64);
        while (i + 16 <= s.len and target - n >= 16) {
            const v: I16 = @bitCast(s[i..][0..16].*);
            n += std.simd.countTrues(v >= min_lead);
            i += 16;
        }
    }
    while (i < s.len) : (i += 1) {
        if (s[i] & 0xC0 == 0x80) continue;
        if (n == target) return i;
        n += 1;
    }
    return s.len;
}

/// Byte offset where code point `target` begins in `s` (or `s.len` when `cpCount(s) == target`),
/// or `null` when `s` holds strictly fewer than `target` code points.
pub fn cpByteOffsetExact(s: []const u8, target: usize) ?usize {
    @setRuntimeSafety(true);
    if (target == 0 and (s.len == 0 or s[0] & 0xC0 != 0x80)) return 0;
    if (target > s.len) return null;
    var i: usize = 0;
    var n: usize = 0;
    if (s.len >= 16 and target >= 16) {
        const I16 = @Vector(16, i8);
        const min_lead: I16 = @splat(-64);
        while (i + 16 <= s.len and target - n >= 16) {
            const v: I16 = @bitCast(s[i..][0..16].*);
            n += std.simd.countTrues(v >= min_lead);
            i += 16;
        }
    }
    while (i < s.len) : (i += 1) {
        if (s[i] & 0xC0 == 0x80) continue;
        if (n == target) return i;
        n += 1;
    }
    return if (n == target) s.len else null;
}

/// Code points `from..to` of `s`.
pub fn cpSlice(s: []const u8, from: usize, to: usize) []const u8 {
    @setRuntimeSafety(true);
    value.spend(s.len / 64 + 1);
    if (from >= to) {
        const end = cpByteOffset(s, to);
        return s[end..end];
    }
    const start = cpByteOffset(s, from);
    if (start >= s.len) return s[s.len..s.len];
    const end = start + cpByteOffset(s[start..], to - from);
    return s[start..end];
}

const testing = std.testing;

fn cpCountScalarRef(s: []const u8) usize {
    @setRuntimeSafety(true);
    var n: usize = 0;
    for (s) |c| {
        if (c & 0xC0 != 0x80) n += 1;
    }
    return n;
}

fn cpSliceScalarRef(s: []const u8, from: usize, to: usize) []const u8 {
    @setRuntimeSafety(true);
    var start: usize = s.len;
    var end: usize = s.len;
    var n: usize = 0;
    for (s, 0..) |c, i| {
        if (c & 0xC0 == 0x80) continue;
        if (n == from) start = i;
        if (n == to) {
            end = i;
            break;
        }
        n += 1;
    }
    return s[@min(start, end)..end];
}

test "template render: SIMD cpCount and cpSlice match scalar reference across lengths, lanes, UTF-8, and u8 batch boundary" {
    @setRuntimeSafety(true);
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [4200]u8 = undefined;

    // Pure ASCII across boundary lengths and past the 255*16 = 4080 accumulator flush boundary.
    for (&buf, 0..) |*b, idx| b.* = @intCast('a' + (idx % 26));
    for (lengths ++ [_]usize{ 4079, 4080, 4081, 4096, 4199 }) |len| {
        try testing.expectEqual(cpCountScalarRef(buf[0..len]), cpCount(buf[0..len]));
        try testing.expectEqual(len, cpCount(buf[0..len]));
    }

    // All 256 byte values individually and combined.
    var all_bytes: [256]u8 = undefined;
    for (&all_bytes, 0..) |*b, idx| {
        b.* = @intCast(idx);
        try testing.expectEqual(cpCountScalarRef(all_bytes[idx .. idx + 1]), cpCount(all_bytes[idx .. idx + 1]));
    }
    try testing.expectEqual(cpCountScalarRef(&all_bytes), cpCount(&all_bytes));

    // All continuation bytes (0x80..0xBF) across boundary lengths.
    @memset(buf[0..300], 0x80);
    for (lengths) |len| {
        try testing.expectEqual(@as(usize, 0), cpCount(buf[0..len]));
        try testing.expectEqual(cpCountScalarRef(buf[0..len]), cpCount(buf[0..len]));
    }

    // Multi-byte UTF-8 (2, 3, 4 bytes) at every lane 0..15 and repeated across boundary lengths.
    const seqs = [_][]const u8{ "\xc3\xa9", "\xe4\xb8\xad", "\xf0\x9f\x98\x80" };
    for (seqs) |seq| {
        for (0..16) |lane| {
            @memset(buf[0..40], 'x');
            @memcpy(buf[lane..][0..seq.len], seq);
            try testing.expectEqual(cpCountScalarRef(buf[0..40]), cpCount(buf[0..40]));
            try testing.expectEqual(cpCountScalarRef(buf[0 .. lane + seq.len]), cpCount(buf[0 .. lane + seq.len]));
            for ([_]usize{ 0, 1, lane, lane + 1, 15, 16, 17, 31, 32, 35, 50 }) |from| {
                for ([_]usize{ 0, 1, lane, lane + 1, 15, 16, 17, 31, 32, 35, 50 }) |to| {
                    const want = cpSliceScalarRef(buf[0..40], from, to);
                    const got = cpSlice(buf[0..40], from, to);
                    try testing.expectEqualStrings(want, got);
                    try testing.expectEqual(@intFromPtr(want.ptr), @intFromPtr(got.ptr));
                }
            }
        }
        var pos: usize = 0;
        while (pos < 300) {
            const take = @min(seq.len, 300 - pos);
            @memcpy(buf[pos..][0..take], seq[0..take]);
            pos += take;
        }
        for (lengths) |len| {
            try testing.expectEqual(cpCountScalarRef(buf[0..len]), cpCount(buf[0..len]));
            const total = cpCount(buf[0..len]);
            for ([_]usize{ 0, 1, 15, 16, 17, total / 2, total, total + 5 }) |a| {
                for ([_]usize{ 0, 1, 15, 16, 17, total / 2, total, total + 5 }) |b| {
                    const want = cpSliceScalarRef(buf[0..len], a, b);
                    const got = cpSlice(buf[0..len], a, b);
                    try testing.expectEqualStrings(want, got);
                    try testing.expectEqual(@intFromPtr(want.ptr), @intFromPtr(got.ptr));
                }
            }
        }
    }

    // Leading continuation byte edge case for cpSlice(s, 0, 0) and cpSlice(s, 0, 1).
    const lead_cont = "\x80\x80abc";
    for ([_]usize{ 0, 1, 2, 5 }) |from| {
        for ([_]usize{ 0, 1, 2, 5 }) |to| {
            const want = cpSliceScalarRef(lead_cont, from, to);
            const got = cpSlice(lead_cont, from, to);
            try testing.expectEqualStrings(want, got);
            try testing.expectEqual(@intFromPtr(want.ptr), @intFromPtr(got.ptr));
        }
    }
}

test "C8 & C3 parity: strSliceByteRange, sliceCount, and cpByteOffsetExact match reference across UTF-8, bounds, and strides" {
    @setRuntimeSafety(true);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. sliceCount matches sliceIndices.len for all combinations of len, start, stop, stride (including minInt/maxInt).
    const lens = [_]usize{ 0, 1, 2, 5, 17 };
    const bounds = [_]?i64{ null, std.math.minInt(i64), -20, -5, -1, 0, 1, 3, 5, 20, std.math.maxInt(i64) };
    const strides = [_]i64{ std.math.minInt(i64), -5, -2, -1, 1, 2, 5, std.math.maxInt(i64) };
    for (lens) |len| {
        for (bounds) |st| {
            for (bounds) |sp| {
                for (strides) |stride| {
                    const picks = try sliceIndices(a, len, st, sp, stride);
                    const ij = sliceEnds(len, st, sp, stride);
                    try testing.expectEqual(picks.len, sliceCount(ij, stride));
                }
            }
        }
    }

    // 2. strSliceByteRange matches reference codepoint-by-codepoint slice on empty, ASCII, CJK, and emoji strings.
    const strings = [_][]const u8{
        "",
        "a",
        "hello world 0123456789abcdef",
        "你好世界🚀café—resume日本語テスト",
        "0123456789abcdef你好🚀0123456789abcdef",
    };
    const str_bounds = [_]?i64{ null, -50, -10, -1, 0, 1, 5, 16, 17, 50, std.math.maxInt(i64) };
    for (strings) |s| {
        const total = cpCount(s);
        for (str_bounds) |st| {
            for (str_bounds) |sp| {
                const ij = sliceEnds(total, st, sp, 1);
                const want = if (ij[0] < ij[1]) cpSliceScalarRef(s, @intCast(ij[0]), @intCast(ij[1])) else "";
                const r = strSliceByteRange(s, st, sp);
                const got = if (r[0] < r[1]) s[r[0]..r[1]] else "";
                try testing.expectEqualStrings(want, got);
            }
        }

        // 3. cpByteOffsetExact matches scalar count+offset reference.
        for (0..total + 4) |target| {
            const want: ?usize = if (target > total) null else if (target == total) s.len else blk: {
                const sl = cpSliceScalarRef(s, target, total);
                break :blk s.len - sl.len;
            };
            try testing.expectEqual(want, cpByteOffsetExact(s, target));
        }
    }
}
