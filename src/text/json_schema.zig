//! JSON Schema → internal IR for grammar-constrained decoding.
//!
//! Supports the "common" subset:
//!   * type (single string or array, incl. null/integer/number/string/boolean/object/array)
//!   * properties / required / additionalProperties (a boolean or a schema)
//!   * items (homogeneous array, `false` for none)
//!   * anyOf / oneOf (treated identically for grammar purposes)
//!   * enum / const (treated as a 1-element enum)
//!   * minLength / maxLength
//!   * minItems / maxItems
//!   * minimum / maximum / exclusiveMinimum / exclusiveMaximum
//!   * pattern (regex; see regex.zig)
//!   * $ref to a local JSON pointer (`#`, `#/$defs/Name`, `#/definitions/Name`),
//!     recursive refs included; any other ref relaxes to `any` and is named in `Schema.relaxed`
//!   * the boolean schemas `true` (any value) and `false` (no value)
//!
//! Strict OpenAI mode: when `additionalProperties` is unspecified, defaults to `false`.
//! A schema no value can meet, or a count past u32, is refused by name (`Detail`), never relaxed.
//!
//! A `Schema` owns an arena allocator; freeing the schema frees every node, string,
//! property name, and compiled regex in one shot.

const std = @import("std");
const regex = @import("regex.zig");
const tokenizer_types = @import("tokenizer_types.zig");

pub const Kind = enum {
    any,
    /// No value (the schema `false`); kept only as a property's schema, where it forbids that key.
    never,
    null_,
    boolean,
    integer,
    number,
    string,
    array,
    object,
    enum_,
    any_of,
};

pub const Property = struct {
    name: []const u8,
    schema: *const Node,
    required: bool,
};

pub const Node = struct {
    kind: Kind,

    // string
    str_min_len: ?u32 = null,
    str_max_len: ?u32 = null,
    str_pattern: ?*const regex.Nfa = null,

    // number / integer
    num_min: ?f64 = null,
    num_max: ?f64 = null,
    num_excl_min: ?f64 = null,
    num_excl_max: ?f64 = null,

    // array
    arr_items: ?*const Node = null,
    arr_min_items: ?u32 = null,
    arr_max_items: ?u32 = null,

    // object
    /// Declared properties plus every `required` name `properties` lacks, sorted by name bytes.
    obj_properties: []const Property = &.{},
    obj_additional: bool = false,
    /// The schema an undeclared key's value meets when `obj_additional`; null = any value.
    obj_additional_schema: ?*const Node = null,
    /// Properties a key may name (schema not `false`), and how many properties are required.
    obj_open: u32 = 0,
    obj_required: u32 = 0,

    // enum / const
    /// The string members, decoded, sorted by bytes.
    enum_strings: []const []const u8 = &.{},
    /// Every other member as canonical JSON text, sorted by bytes.
    enum_literals: []const []const u8 = &.{},

    // any_of (and one_of)
    any_of_options: []const *const Node = &.{},

    /// Minimum additional stack frames below this node's own frame needed to emit a conforming value
    /// (0 for scalars/`any`/`enum_`, >= 1 for containers, min-branch for `any_of`, capped at `max_schema_depth + 1`).
    min_depth: u8 = 0,
    /// Maximum `min_depth` among an object's non-`never` properties and `additionalProperties` schema.
    obj_max_prop_min_depth: u8 = 0,
};

pub const Schema = struct {
    arena: std.heap.ArenaAllocator,
    root: *const Node,
    /// Upper bound on simultaneous `seen` u64 words across all open objects up to depth `max_schema_depth`.
    max_seen_words: u32 = 0,
    /// The first construct the parser relaxed to `any` (an unresolved `$ref`), named; null when there is none.
    /// The grammar's own best-effort constructs (anyOf, pattern, numeric bounds) are not counted here.
    relaxed: ?[]const u8 = null,

    pub fn deinit(self: *Schema) void {
        self.arena.deinit();
    }
};

/// Deepest schema-within-schema nesting `parse` accepts.
pub const max_schema_depth: usize = tokenizer_types.max_schema_depth;
/// Maximum total schema nodes visited in one parse or tool-schema traversal.
pub const max_schema_visits: usize = tokenizer_types.max_schema_visits;
/// Maximum raw entries accepted in a `"type": [...]` list before deduplication.
pub const max_type_list_len: usize = tokenizer_types.max_type_list_len;
/// Maximum compiled regex `pattern` constraints per schema.
pub const max_schema_patterns: usize = 64;
/// Maximum cumulative compiled NFA states across all `pattern`s in one schema.
pub const max_schema_regex_states: usize = 8192;

/// Shared global node-visit budget for JSON Schema traversal (`json_schema.zig` and `tool_schema.zig`).
/// Caps total visited schema nodes across branching (`anyOf`/`oneOf`/`allOf`), `$ref` hops,
/// `type` lists, object properties, and array items so adversarial DAGs fail closed in bounded time.
pub const SchemaVisitBudget = tokenizer_types.SchemaVisitBudget;

pub const ParseError = error{
    InvalidSchema,
    UnsupportedConstruct,
    OutOfMemory,
    InvalidPattern,
};

/// What `parseExplained` could not enforce, in words a client can act on.
pub const Detail = tokenizer_types.SchemaDetail;

/// Parse a `std.json.Value` into a `Schema`. The returned schema owns its memory.
pub fn parse(gpa: std.mem.Allocator, value: std.json.Value) ParseError!Schema {
    return parseExplained(gpa, value, null);
}

/// `parse`, naming in `detail` the construct that failed it.
pub fn parseExplained(gpa: std.mem.Allocator, value: std.json.Value, detail: ?*Detail) ParseError!Schema {
    var schema: Schema = .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .root = undefined,
    };
    errdefer schema.arena.deinit();

    var ctx: Ctx = .{ .arena = schema.arena.allocator(), .root = value, .detail = detail };
    // The root is the `#` ref, so a recursive ref back to it lands on this node.
    schema.root = try parseRef(&ctx, "#", 0);
    try resolveDeferredEnums(&ctx);
    if (ctx.deferred_enums.items.len > 0) try pruneNeverNodes(ctx.arena, ctx.nodes.items);
    if (schema.root.kind == .never) return ctx.invalid("the schema is false: no value conforms", .{});
    computeMinDepths(ctx.nodes.items);
    if (@as(usize, 1) + schema.root.min_depth > max_schema_depth) {
        return ctx.invalid("schema requires nesting deeper than {d} frames", .{max_schema_depth});
    }
    schema.max_seen_words = try computeMaxSeenWords(gpa, ctx.nodes.items, schema.root);
    schema.relaxed = ctx.relaxed;
    return schema;
}

const DeferredEnum = struct {
    node: *Node,
    items: []std.json.Value,
    siblings: EnumSiblings,
};

const Ctx = struct {
    arena: std.mem.Allocator,
    root: std.json.Value,
    refs: std.StringHashMapUnmanaged(*Node) = .empty,
    nodes: std.ArrayListUnmanaged(*Node) = .empty,
    resolving_refs: std.ArrayListUnmanaged(*const Node) = .empty,
    deferred_enums: std.ArrayListUnmanaged(DeferredEnum) = .empty,
    track_unsettled: bool = false,
    hit_unsettled: bool = false,
    budget: SchemaVisitBudget = .{},
    pattern_count: usize = 0,
    regex_states_used: usize = 0,
    detail: ?*Detail = null,
    relaxed: ?[]const u8 = null,

    fn allocNode(self: *Ctx, val: Node) ParseError!*Node {
        const node = try self.arena.create(Node);
        node.* = val;
        try self.nodes.append(self.arena, node);
        return node;
    }

    fn failBudget(self: *Ctx) ParseError {
        self.budget.visited = self.budget.limit;
        return self.invalid("schema exceeds maximum node visit budget ({d})", .{self.budget.limit});
    }

    fn consumeVisit(self: *Ctx) ParseError!void {
        if (!self.budget.consume()) {
            return self.failBudget();
        }
    }

    fn isUnsettled(self: *const Ctx, node: *const Node) bool {
        for (self.resolving_refs.items) |r| {
            if (r == node) return true;
        }
        for (self.deferred_enums.items) |de| {
            if (de.node == node) return true;
        }
        return false;
    }

    fn refuse(self: *Ctx, err: ParseError, comptime fmt: []const u8, args: anytype) ParseError {
        if (self.detail) |d| d.set(fmt, args);
        return err;
    }

    fn unsupported(self: *Ctx, comptime fmt: []const u8, args: anytype) ParseError {
        return self.refuse(error.UnsupportedConstruct, fmt, args);
    }

    fn invalid(self: *Ctx, comptime fmt: []const u8, args: anytype) ParseError {
        return self.refuse(error.InvalidSchema, fmt, args);
    }

    /// A construct the grammar cannot enforce becomes `any`, and the first one is named for the strict gate.
    fn relax(self: *Ctx, comptime fmt: []const u8, args: anytype) ParseError!*const Node {
        if (self.relaxed == null) self.relaxed = try std.fmt.allocPrint(self.arena, fmt, args);
        return self.allocNode(.{ .kind = .any });
    }
};

/// Compute exact minimum required container depth on every node via monotone decreasing fixed-point
/// relaxation from `cap` (handles `.any_of`, constrained `.array`, constrained `.object`, and `.never`).
fn computeMinDepths(nodes: []*Node) void {
    const cap: u8 = @intCast(max_schema_depth + 1);
    for (nodes) |n| {
        n.min_depth = switch (n.kind) {
            .never, .any_of => cap,
            .array => if ((n.arr_min_items orelse 0) == 0) 1 else cap,
            .object => if (n.obj_required == 0) 1 else cap,
            .any, .null_, .boolean, .integer, .number, .string, .enum_ => 0,
        };
        n.obj_max_prop_min_depth = 0;
    }
    var iter: usize = 0;
    while (iter <= nodes.len) : (iter += 1) {
        var changed = false;
        for (nodes) |n| {
            var want: u8 = n.min_depth;
            switch (n.kind) {
                .any_of => {
                    var best: u8 = cap;
                    for (n.any_of_options) |opt| {
                        if (opt.min_depth < best) best = opt.min_depth;
                    }
                    want = best;
                },
                .array => {
                    if ((n.arr_min_items orelse 0) > 0) {
                        const child_d: u8 = if (n.arr_items) |it| it.min_depth else 0;
                        want = @min(cap, child_d +| 1);
                    }
                },
                .object => {
                    if (n.obj_required > 0) {
                        var max_req: u8 = 0;
                        for (n.obj_properties) |p| {
                            if (!p.required) continue;
                            if (p.schema.min_depth > max_req) max_req = p.schema.min_depth;
                        }
                        want = @min(cap, max_req +| 1);
                    }
                },
                else => {},
            }
            if (want < n.min_depth) {
                n.min_depth = want;
                changed = true;
            }
        }
        if (!changed) break;
    }
    for (nodes) |n| {
        if (n.kind != .object) continue;
        var max_child: u8 = if (n.obj_additional)
            (if (n.obj_additional_schema) |s| s.min_depth else 0)
        else
            0;
        for (n.obj_properties) |p| {
            if (p.schema.kind != .never and p.schema.min_depth > max_child) {
                max_child = p.schema.min_depth;
            }
        }
        n.obj_max_prop_min_depth = max_child;
    }
}

/// Exact DP upper bound on simultaneous `seen` u64 words across any valid container stack of
/// depth `<= max_schema_depth` starting at `root`. Non-recursive schemas get their tight path sum
/// (staying `<= 8` for inline storage); recursive schemas are bounded at depth `max_schema_depth`.
fn computeMaxSeenWords(gpa: std.mem.Allocator, nodes: []*Node, root: *const Node) ParseError!u32 {
    if (nodes.len == 0) return 0;
    var index_map: std.AutoHashMapUnmanaged(*const Node, usize) = .empty;
    defer index_map.deinit(gpa);
    try index_map.ensureTotalCapacity(gpa, @intCast(nodes.len));
    for (nodes, 0..) |n, i| index_map.putAssumeCapacity(n, i);

    const dp_a = try gpa.alloc(u32, nodes.len);
    defer gpa.free(dp_a);
    const dp_b = try gpa.alloc(u32, nodes.len);
    defer gpa.free(dp_b);
    @memset(dp_a, 0);

    var prev = dp_a;
    var cur = dp_b;
    for (0..max_schema_depth) |_| {
        for (nodes, 0..) |n, i| {
            var best_child: u32 = 0;
            switch (n.kind) {
                .object => {
                    for (n.obj_properties) |p| {
                        if (p.schema.kind == .never) continue;
                        if (index_map.get(p.schema)) |ci| {
                            if (prev[ci] > best_child) best_child = prev[ci];
                        }
                    }
                    if (n.obj_additional) {
                        if (n.obj_additional_schema) |s| {
                            if (index_map.get(s)) |ci| {
                                if (prev[ci] > best_child) best_child = prev[ci];
                            }
                        }
                    }
                    const own: u32 = @intCast((n.obj_properties.len + 63) / 64);
                    cur[i] = own +| best_child;
                },
                .array => {
                    if (n.arr_items) |it| {
                        if (index_map.get(it)) |ci| best_child = prev[ci];
                    }
                    cur[i] = best_child;
                },
                .any_of => {
                    for (n.any_of_options) |opt| {
                        if (index_map.get(opt)) |ci| {
                            if (prev[ci] > best_child) best_child = prev[ci];
                        }
                    }
                    cur[i] = best_child;
                },
                else => cur[i] = 0,
            }
        }
        const tmp = prev;
        prev = cur;
        cur = tmp;
    }
    const root_idx = index_map.get(root) orelse return 0;
    return prev[root_idx];
}

/// A client's name or value cut to what a message can carry.
fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 40)];
}

/// The slot is memoised before its target parses, so a recursive ref points back at it;
/// the grammar only follows a child when it descends into it.
fn parseRef(ctx: *Ctx, ref: []const u8, depth: usize) ParseError!*const Node {
    try ctx.consumeVisit();
    if (ctx.refs.get(ref)) |slot| return slot;
    var cur_ref = ref;
    var target = (try resolvePointer(ctx.arena, ctx.root, cur_ref)) orelse return ctx.relax("$ref '{s}' does not resolve to a local schema", .{clip(ref)});
    var hops: u8 = 0;
    while (target == .object) : (hops += 1) {
        const next = target.object.get("$ref") orelse break;
        if (next != .string) break;
        if (hops == 16) return ctx.relax("$ref '{s}' never reaches a schema", .{clip(ref)});
        cur_ref = next.string;
        if (ctx.refs.get(cur_ref)) |existing| {
            try ctx.refs.put(ctx.arena, ref, existing);
            return existing;
        }
        target = (try resolvePointer(ctx.arena, ctx.root, cur_ref)) orelse return ctx.relax("$ref '{s}' does not resolve to a local schema", .{clip(cur_ref)});
    }
    // What a ref back into this slot reads while its target parses: a cycle is never the schema `false`.
    const slot = try ctx.allocNode(.{ .kind = .any });
    try ctx.refs.put(ctx.arena, ref, slot);
    if (!std.mem.eql(u8, cur_ref, ref)) try ctx.refs.put(ctx.arena, cur_ref, slot);
    try ctx.resolving_refs.append(ctx.arena, slot);
    defer _ = ctx.resolving_refs.pop();
    const parsed = try parseNode(ctx, target, depth);
    slot.* = parsed.*;
    for (ctx.deferred_enums.items) |*de| {
        if (de.node == parsed) de.node = slot;
    }
    return slot;
}

/// A local JSON pointer into the root's objects; anything else is unresolved.
fn resolvePointer(arena: std.mem.Allocator, root: std.json.Value, ref: []const u8) ParseError!?std.json.Value {
    if (ref.len == 0 or ref[0] != '#') return null;
    if (ref.len == 1) return root;
    if (ref[1] != '/') return null;
    var node = root;
    var it = std.mem.splitScalar(u8, ref[2..], '/');
    while (it.next()) |escaped| {
        if (node != .object) return null;
        if (std.mem.indexOfScalar(u8, escaped, '~') == null) {
            node = node.object.get(escaped) orelse return null;
            continue;
        }
        var stack_buf: [256]u8 = undefined;
        const dst: []u8 = if (escaped.len <= stack_buf.len) &stack_buf else try arena.alloc(u8, escaped.len);
        var len: usize = 0;
        var i: usize = 0;
        while (i < escaped.len) : (i += 1) {
            dst[len] = escaped[i];
            if (escaped[i] == '~' and i + 1 < escaped.len and (escaped[i + 1] == '0' or escaped[i + 1] == '1')) {
                dst[len] = if (escaped[i + 1] == '1') '/' else '~';
                i += 1;
            }
            len += 1;
        }
        node = node.object.get(dst[0..len]) orelse return null;
    }
    return node;
}

fn parseNode(ctx: *Ctx, value: std.json.Value, depth: usize) ParseError!*const Node {
    const arena = ctx.arena;
    try ctx.consumeVisit();
    if (depth > max_schema_depth) return ctx.invalid("schema nesting is deeper than {d}", .{max_schema_depth});
    if (value == .bool) return ctx.allocNode(.{ .kind = if (value.bool) .any else .never });
    if (value != .object) return ctx.invalid("a schema must be an object or a boolean", .{});
    const obj = value.object;

    if (obj.get("$ref")) |r| {
        if (r == .string) return parseRef(ctx, r.string, depth);
    }

    // anyOf / oneOf — branching schemas. Both compile to a Kind.any_of node.
    if (obj.get("anyOf")) |v| return try parseAnyOf(ctx, "anyOf", v, depth);
    if (obj.get("oneOf")) |v| return try parseAnyOf(ctx, "oneOf", v, depth);

    // enum / const — one or more allowed literal values, filtered by sibling constraints.
    if (obj.get("const")) |v| {
        if (obj.get("enum")) |ev| {
            if (ev != .array) return ctx.invalid("'enum' must be an array", .{});
            if (ev.array.items.len == 0) return ctx.invalid("'enum' lists no value", .{});
            if (ev.array.items.len > ctx.budget.limit -| ctx.budget.visited) {
                return ctx.failBudget();
            }
            const c_canon = try canonicalEnumJson(ctx, v);
            var in_enum = false;
            for (ev.array.items) |item| {
                const i_canon = try canonicalEnumJson(ctx, item);
                if (std.mem.eql(u8, c_canon, i_canon)) {
                    in_enum = true;
                    break;
                }
            }
            if (!in_enum) {
                _ = try parseEnumSiblings(ctx, obj, depth);
                return ctx.allocNode(.{ .kind = .never });
            }
        }
        return makeEnum(ctx, obj, &.{v}, depth);
    }
    if (obj.get("enum")) |v| {
        if (v != .array) return ctx.invalid("'enum' must be an array", .{});
        return makeEnum(ctx, obj, v.array.items, depth);
    }

    // type — may be a string or an array of strings. Array form deduplicates and compiles to anyOf.
    // Unspecified type — `any`: consumers allow any JSON value.
    const type_val = obj.get("type") orelse return ctx.allocNode(.{ .kind = .any });

    if (type_val == .array) {
        if (type_val.array.items.len == 0) return ctx.invalid("'type' lists no type", .{});
        if (type_val.array.items.len > max_type_list_len) {
            return ctx.invalid("'type' lists more than {d} entries", .{max_type_list_len});
        }
        // Deduplicate type names in declaration order so repeated entries (e.g. ["object","object"])
        // never re-parse the same object/array subtree exponentially.
        var unique: [7][]const u8 = undefined;
        var n_unique: usize = 0;
        for (type_val.array.items) |t| {
            if (t != .string) return ctx.invalid("'type' must be a string or an array of strings", .{});
            var dup = false;
            for (unique[0..n_unique]) |prev| {
                if (std.mem.eql(u8, prev, t.string)) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (n_unique == unique.len) {
                return ctx.unsupported("type '{s}' is not supported", .{t.string[0..@min(t.string.len, 48)]});
            }
            unique[n_unique] = t.string;
            n_unique += 1;
        }
        if (n_unique == 1) {
            return try parseSingleType(ctx, obj, unique[0], depth);
        }
        var options = try arena.alloc(*const Node, n_unique);
        for (unique[0..n_unique], 0..) |t_name, i| {
            try ctx.consumeVisit();
            options[i] = try parseSingleType(ctx, obj, t_name, depth);
        }
        return ctx.allocNode(.{ .kind = .any_of, .any_of_options = options });
    }
    if (type_val != .string) return ctx.invalid("'type' must be a string or an array of strings", .{});
    return try parseSingleType(ctx, obj, type_val.string, depth);
}

fn parseAnyOf(ctx: *Ctx, key: []const u8, v: std.json.Value, depth: usize) ParseError!*const Node {
    const arena = ctx.arena;
    if (v != .array or v.array.items.len == 0) return ctx.invalid("'{s}' must be a non-empty array", .{key});
    if (v.array.items.len > ctx.budget.limit -| ctx.budget.visited) {
        return ctx.failBudget();
    }
    var options = try arena.alloc(*const Node, v.array.items.len);
    var n: usize = 0;
    for (v.array.items) |item| {
        const option = try parseNode(ctx, item, depth + 1);
        if (option.kind == .never) continue; // an option no value meets adds nothing to the union
        options[n] = option;
        n += 1;
    }
    if (n == 0) return ctx.invalid("every '{s}' option is false: no value conforms", .{key});
    return ctx.allocNode(.{ .kind = .any_of, .any_of_options = options[0..n] });
}

fn parseSingleType(ctx: *Ctx, obj: std.json.ObjectMap, t: []const u8, depth: usize) ParseError!*const Node {
    const arena = ctx.arena;
    const node = try ctx.allocNode(.{ .kind = .any });

    if (std.mem.eql(u8, t, "null")) {
        node.* = .{ .kind = .null_ };
    } else if (std.mem.eql(u8, t, "boolean")) {
        node.* = .{ .kind = .boolean };
    } else if (std.mem.eql(u8, t, "integer") or std.mem.eql(u8, t, "number")) {
        node.* = .{
            .kind = if (t[0] == 'i') .integer else .number,
            .num_min = readF64(obj, "minimum"),
            .num_max = readF64(obj, "maximum"),
            .num_excl_min = readF64(obj, "exclusiveMinimum"),
            .num_excl_max = readF64(obj, "exclusiveMaximum"),
        };
    } else if (std.mem.eql(u8, t, "string")) {
        var pattern_nfa: ?*const regex.Nfa = null;
        if (obj.get("pattern")) |pv| {
            if (pv != .string) return ctx.invalid("'pattern' must be a string", .{});
            if (ctx.pattern_count >= max_schema_patterns) {
                return ctx.refuse(error.InvalidPattern, "schema exceeds maximum of {d} string 'pattern' constraints", .{max_schema_patterns});
            }
            const remaining = max_schema_regex_states -| ctx.regex_states_used;
            if (remaining == 0) {
                return ctx.refuse(error.InvalidPattern, "schema exceeds maximum compiled 'pattern' state budget ({d})", .{max_schema_regex_states});
            }
            pattern_nfa = regex.compileWithStateLimit(arena, pv.string, remaining) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.RegexTooDeep => ctx.refuse(error.InvalidPattern, "string 'pattern' nesting exceeds maximum depth {d}", .{regex.max_parse_depth}),
                else => ctx.refuse(error.InvalidPattern, "string 'pattern' {s} does not compile or exceeds state budget", .{pv.string[0..@min(pv.string.len, 48)]}),
            };
            ctx.pattern_count += 1;
            ctx.regex_states_used += pattern_nfa.?.stateCount();
        }
        const min = try readCount(ctx, obj, "minLength");
        const max = try readCount(ctx, obj, "maxLength");
        if (min != null and max != null and min.? > max.?) return ctx.invalid("'minLength' {d} exceeds 'maxLength' {d}", .{ min.?, max.? });
        node.* = .{ .kind = .string, .str_min_len = min, .str_max_len = max, .str_pattern = pattern_nfa };
    } else if (std.mem.eql(u8, t, "array")) {
        const min = try readCount(ctx, obj, "minItems");
        var max = try readCount(ctx, obj, "maxItems");
        var items_node: ?*const Node = null;
        if (obj.get("items")) |iv| {
            // Tuple form (`items: [a, b]`) is not in our subset.
            if (iv == .array) return ctx.unsupported("array 'items' as a list of schemas (tuple form) is not supported", .{});
            const items = try parseNode(ctx, iv, depth + 1);
            if (items.kind == .never) {
                if ((min orelse 0) > 0) return ctx.invalid("'items' is false but 'minItems' is {d}", .{min.?});
                max = 0;
            } else items_node = items;
        }
        if (min != null and max != null and min.? > max.?) return ctx.invalid("'minItems' {d} exceeds 'maxItems' {d}", .{ min.?, max.? });
        node.* = .{ .kind = .array, .arr_items = items_node, .arr_min_items = min, .arr_max_items = max };
    } else if (std.mem.eql(u8, t, "object")) {
        node.* = try parseObject(ctx, obj, depth);
    } else {
        return ctx.unsupported("type '{s}' is not supported", .{t[0..@min(t.len, 48)]});
    }

    return node;
}

/// An object node: its declared properties, plus each `required` name they lack, which takes the
/// `additionalProperties` schema, so the grammar holds one required set.
fn parseObject(ctx: *Ctx, obj: std.json.ObjectMap, depth: usize) ParseError!Node {
    const arena = ctx.arena;
    // additionalProperties defaults to `false` (OpenAI strict semantics).
    var additional = false;
    var extra: ?*const Node = null;
    if (obj.get("additionalProperties")) |ap| {
        if (ap == .bool) additional = ap.bool else {
            const s = try parseNode(ctx, ap, depth + 1);
            additional = s.kind != .never;
            if (additional) extra = s;
        }
    }

    var required: std.StringArrayHashMapUnmanaged(void) = .empty;
    if (obj.get("required")) |r| {
        if (r != .array) return ctx.invalid("'required' must be an array of strings", .{});
        if (r.array.items.len > ctx.budget.limit -| ctx.budget.visited) {
            return ctx.failBudget();
        }
        for (r.array.items) |item| {
            try ctx.consumeVisit();
            if (item != .string) return ctx.invalid("'required' must be an array of strings", .{});
            try required.put(arena, item.string, {});
        }
    }
    const declared: std.json.ObjectMap = if (obj.get("properties")) |pv| blk: {
        if (pv != .object) return ctx.invalid("'properties' must be an object", .{});
        break :blk pv.object;
    } else .empty;
    if (declared.count() > ctx.budget.limit -| ctx.budget.visited) {
        return ctx.failBudget();
    }

    var props: std.ArrayListUnmanaged(Property) = .empty;
    try props.ensureTotalCapacity(arena, declared.count() + required.count());
    var it = declared.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        const child = try parseNode(ctx, entry.value_ptr.*, depth + 1);
        const is_required = required.contains(name);
        if (is_required and child.kind == .never) return ctx.invalid("required '{s}' has the schema false", .{clip(name)});
        props.appendAssumeCapacity(.{ .name = try arena.dupe(u8, name), .schema = child, .required = is_required });
    }
    for (required.keys()) |name| {
        if (declared.contains(name)) continue;
        if (!additional) return ctx.invalid("required '{s}' is not in 'properties' and 'additionalProperties' is false", .{clip(name)});
        props.appendAssumeCapacity(.{ .name = try arena.dupe(u8, name), .schema = extra orelse try ctx.allocNode(.{ .kind = .any }), .required = true });
    }
    // Sorted by bytes: the grammar narrows a key being typed to a run of this list.
    std.mem.sortUnstable(Property, props.items, {}, lessThanProperty);

    var open: u32 = 0;
    for (props.items) |p| open += @intFromBool(p.schema.kind != .never);
    return .{
        .kind = .object,
        .obj_properties = props.items,
        .obj_additional = additional,
        .obj_additional_schema = extra,
        .obj_open = open,
        .obj_required = @intCast(required.count()),
    };
}

fn lessThanProperty(_: void, a: Property, b: Property) bool {
    return std.mem.lessThan(u8, a.name, b.name);
}

fn lessThanBytes(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

const EnumTypeMask = packed struct(u8) {
    null_: bool = false,
    boolean: bool = false,
    integer: bool = false,
    number: bool = false,
    string: bool = false,
    array: bool = false,
    object: bool = false,
    _pad: u1 = 0,

    const all: EnumTypeMask = .{
        .null_ = true,
        .boolean = true,
        .integer = true,
        .number = true,
        .string = true,
        .array = true,
        .object = true,
    };

    fn add(self: *EnumTypeMask, t: []const u8) bool {
        if (std.mem.eql(u8, t, "null")) {
            self.null_ = true;
        } else if (std.mem.eql(u8, t, "boolean")) {
            self.boolean = true;
        } else if (std.mem.eql(u8, t, "integer")) {
            self.integer = true;
        } else if (std.mem.eql(u8, t, "number")) {
            self.number = true;
        } else if (std.mem.eql(u8, t, "string")) {
            self.string = true;
        } else if (std.mem.eql(u8, t, "array")) {
            self.array = true;
        } else if (std.mem.eql(u8, t, "object")) {
            self.object = true;
        } else return false;
        return true;
    }
};

const EnumSiblings = struct {
    types: EnumTypeMask,
    str_min: ?u32 = null,
    str_max: ?u32 = null,
    str_pattern: ?*const regex.Nfa = null,
    arr_min: ?u32 = null,
    arr_max: ?u32 = null,
    arr_items: ?*const Node = null,
    obj_node: ?Node = null,
    num_min: ?f64 = null,
    num_max: ?f64 = null,
    num_excl_min: ?f64 = null,
    num_excl_max: ?f64 = null,

    fn matchesNumber(self: EnumSiblings, f: f64, is_int: bool) bool {
        if (!std.math.isFinite(f)) return false;
        if (!(self.types.number or (self.types.integer and is_int))) return false;
        if (self.num_min) |lo| if (f < lo) return false;
        if (self.num_max) |hi| if (f > hi) return false;
        if (self.num_excl_min) |lo| if (f <= lo) return false;
        if (self.num_excl_max) |hi| if (f >= hi) return false;
        return true;
    }

    fn matches(self: EnumSiblings, ctx: *Ctx, v: std.json.Value) ParseError!bool {
        return switch (v) {
            .null => self.types.null_,
            .bool => self.types.boolean,
            .integer => |i| self.matchesNumber(@floatFromInt(i), true),
            .float => |f| self.matchesNumber(f, std.math.isFinite(f) and @trunc(f) == f),
            .number_string => |s| blk: {
                const f = std.fmt.parseFloat(f64, s) catch break :blk false;
                const is_int = (std.fmt.parseInt(i128, s, 10) catch null) != null or (std.math.isFinite(f) and @trunc(f) == f);
                break :blk self.matchesNumber(f, is_int);
            },
            .string => |s| blk: {
                if (!self.types.string) break :blk false;
                if (self.str_min != null or self.str_max != null) {
                    const cp_len = std.unicode.utf8CountCodepoints(s) catch break :blk false;
                    if (self.str_min) |lo| if (cp_len < lo) break :blk false;
                    if (self.str_max) |hi| if (cp_len > hi) break :blk false;
                }
                if (self.str_pattern) |nfa| {
                    const matched = regex.search(ctx.arena, nfa, s) catch |err| return switch (err) {
                        error.OutOfMemory => error.OutOfMemory,
                        else => false,
                    };
                    if (!matched) break :blk false;
                }
                break :blk true;
            },
            .array => |arr| blk: {
                if (!self.types.array) break :blk false;
                if (self.arr_min) |lo| if (arr.items.len < lo) break :blk false;
                if (self.arr_max) |hi| if (arr.items.len > hi) break :blk false;
                if (self.arr_items) |item_schema| {
                    for (arr.items) |elem| {
                        if (!try nodeMatchesValue(ctx, item_schema, elem, 1)) break :blk false;
                    }
                }
                break :blk true;
            },
            .object => blk: {
                if (!self.types.object) break :blk false;
                if (self.obj_node) |*on| {
                    break :blk try nodeMatchesValue(ctx, on, v, 0);
                }
                break :blk true;
            },
        };
    }
};

fn nodeMatchesNumber(node: *const Node, f: f64, is_int: bool) bool {
    if (!std.math.isFinite(f)) return false;
    if (node.kind == .integer and !is_int) return false;
    if (node.num_min) |lo| if (f < lo) return false;
    if (node.num_max) |hi| if (f > hi) return false;
    if (node.num_excl_min) |lo| if (f <= lo) return false;
    if (node.num_excl_max) |hi| if (f >= hi) return false;
    return true;
}

fn containsSortedBytes(sorted: []const []const u8, needle: []const u8) bool {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        switch (std.mem.order(u8, sorted[mid], needle)) {
            .eq => return true,
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return false;
}

fn findSortedProperty(sorted: []const Property, name: []const u8) ?*const Node {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        switch (std.mem.order(u8, sorted[mid].name, name)) {
            .eq => return sorted[mid].schema,
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return null;
}

fn nodeMatchesValue(ctx: *Ctx, node: *const Node, v: std.json.Value, depth: usize) ParseError!bool {
    try ctx.consumeVisit();
    if (ctx.track_unsettled and ctx.isUnsettled(node)) ctx.hit_unsettled = true;
    if (depth > max_schema_depth) return false;
    return switch (node.kind) {
        .any => true,
        .never => false,
        .null_ => v == .null,
        .boolean => v == .bool,
        .integer, .number => switch (v) {
            .integer => |i| nodeMatchesNumber(node, @floatFromInt(i), true),
            .float => |f| nodeMatchesNumber(node, f, std.math.isFinite(f) and @trunc(f) == f),
            .number_string => |s| blk: {
                const f = std.fmt.parseFloat(f64, s) catch break :blk false;
                const is_int = (std.fmt.parseInt(i128, s, 10) catch null) != null or (std.math.isFinite(f) and @trunc(f) == f);
                break :blk nodeMatchesNumber(node, f, is_int);
            },
            else => false,
        },
        .string => switch (v) {
            .string => |s| blk: {
                if (node.str_min_len != null or node.str_max_len != null) {
                    const cp_len = std.unicode.utf8CountCodepoints(s) catch break :blk false;
                    if (node.str_min_len) |lo| if (cp_len < lo) break :blk false;
                    if (node.str_max_len) |hi| if (cp_len > hi) break :blk false;
                }
                if (node.str_pattern) |nfa| {
                    const matched = regex.search(ctx.arena, nfa, s) catch |err| return switch (err) {
                        error.OutOfMemory => error.OutOfMemory,
                        else => false,
                    };
                    if (!matched) break :blk false;
                }
                break :blk true;
            },
            else => false,
        },
        .array => switch (v) {
            .array => |arr| blk: {
                if (node.arr_min_items) |lo| if (arr.items.len < lo) break :blk false;
                if (node.arr_max_items) |hi| if (arr.items.len > hi) break :blk false;
                if (node.arr_items) |item_schema| {
                    for (arr.items) |elem| {
                        if (!try nodeMatchesValue(ctx, item_schema, elem, depth + 1)) break :blk false;
                    }
                }
                break :blk true;
            },
            else => false,
        },
        .object => switch (v) {
            .object => |obj| blk: {
                if (node.obj_required > 0) {
                    for (node.obj_properties) |prop| {
                        if (prop.required and !obj.contains(prop.name)) break :blk false;
                    }
                }
                var it = obj.iterator();
                while (it.next()) |entry| {
                    try ctx.consumeVisit();
                    const key = entry.key_ptr.*;
                    const val = entry.value_ptr.*;
                    if (findSortedProperty(node.obj_properties, key)) |ps| {
                        if (!try nodeMatchesValue(ctx, ps, val, depth + 1)) break :blk false;
                    } else {
                        if (!node.obj_additional) break :blk false;
                        if (node.obj_additional_schema) |extra| {
                            if (!try nodeMatchesValue(ctx, extra, val, depth + 1)) break :blk false;
                        }
                    }
                }
                break :blk true;
            },
            else => false,
        },
        .enum_ => switch (v) {
            .string => |s| containsSortedBytes(node.enum_strings, s),
            else => blk: {
                const canon = canonicalJson(ctx, v) catch |err| return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    error.InvalidSchema => if (ctx.budget.exhausted() or (ctx.detail != null and ctx.detail.?.len > 0)) error.InvalidSchema else false,
                    else => false,
                };
                break :blk containsSortedBytes(node.enum_literals, canon);
            },
        },
        .any_of => blk: {
            for (node.any_of_options) |opt| {
                if (try nodeMatchesValue(ctx, opt, v, depth + 1)) break :blk true;
            }
            break :blk false;
        },
    };
}

fn parseEnumObjectSibling(ctx: *Ctx, obj: std.json.ObjectMap, depth: usize) ParseError!Node {
    const arena = ctx.arena;
    // Unlike standalone `parseObject` (OpenAI strict mode), an `enum`/`const` object schema without an
    // explicit `additionalProperties` keyword allows undeclared keys on the literal enum values.
    var additional = true;
    var extra: ?*const Node = null;
    if (obj.get("additionalProperties")) |ap| {
        if (ap == .bool) additional = ap.bool else {
            const s = try parseNode(ctx, ap, depth + 1);
            additional = s.kind != .never;
            if (additional) extra = s;
        }
    }

    var required: std.StringArrayHashMapUnmanaged(void) = .empty;
    if (obj.get("required")) |r| {
        if (r != .array) return ctx.invalid("'required' must be an array of strings", .{});
        if (r.array.items.len > ctx.budget.limit -| ctx.budget.visited) {
            return ctx.failBudget();
        }
        for (r.array.items) |item| {
            try ctx.consumeVisit();
            if (item != .string) return ctx.invalid("'required' must be an array of strings", .{});
            try required.put(arena, item.string, {});
        }
    }
    const declared: std.json.ObjectMap = if (obj.get("properties")) |pv| blk: {
        if (pv != .object) return ctx.invalid("'properties' must be an object", .{});
        break :blk pv.object;
    } else .empty;
    if (declared.count() > ctx.budget.limit -| ctx.budget.visited) {
        return ctx.failBudget();
    }

    var props: std.ArrayListUnmanaged(Property) = .empty;
    try props.ensureTotalCapacity(arena, declared.count() + required.count());
    var it = declared.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        const child = try parseNode(ctx, entry.value_ptr.*, depth + 1);
        const is_required = required.contains(name);
        props.appendAssumeCapacity(.{ .name = try arena.dupe(u8, name), .schema = child, .required = is_required });
    }
    for (required.keys()) |name| {
        if (declared.contains(name)) continue;
        const req_schema: *const Node = if (!additional)
            try ctx.allocNode(.{ .kind = .never })
        else
            extra orelse try ctx.allocNode(.{ .kind = .any });
        props.appendAssumeCapacity(.{ .name = try arena.dupe(u8, name), .schema = req_schema, .required = true });
    }
    std.mem.sortUnstable(Property, props.items, {}, lessThanProperty);
    return .{
        .kind = .object,
        .obj_properties = props.items,
        .obj_additional = additional,
        .obj_additional_schema = extra,
        .obj_required = @intCast(required.count()),
    };
}

fn parseEnumSiblings(ctx: *Ctx, obj: std.json.ObjectMap, depth: usize) ParseError!EnumSiblings {
    var types: EnumTypeMask = EnumTypeMask.all;
    if (obj.get("type")) |type_val| {
        types = .{};
        if (type_val == .string) {
            if (!types.add(type_val.string)) {
                return ctx.unsupported("type '{s}' is not supported", .{type_val.string[0..@min(type_val.string.len, 48)]});
            }
        } else if (type_val == .array) {
            if (type_val.array.items.len == 0) return ctx.invalid("'type' lists no type", .{});
            if (type_val.array.items.len > max_type_list_len) {
                return ctx.invalid("'type' lists more than {d} entries", .{max_type_list_len});
            }
            for (type_val.array.items) |t| {
                if (t != .string) return ctx.invalid("'type' must be a string or an array of strings", .{});
                if (!types.add(t.string)) {
                    return ctx.unsupported("type '{s}' is not supported", .{t.string[0..@min(t.string.len, 48)]});
                }
            }
        } else {
            return ctx.invalid("'type' must be a string or an array of strings", .{});
        }
    }

    var out: EnumSiblings = .{ .types = types };

    if (types.string) {
        if (obj.get("pattern")) |pv| {
            if (pv != .string) return ctx.invalid("'pattern' must be a string", .{});
            if (ctx.pattern_count >= max_schema_patterns) {
                return ctx.refuse(error.InvalidPattern, "schema exceeds maximum of {d} string 'pattern' constraints", .{max_schema_patterns});
            }
            const remaining = max_schema_regex_states -| ctx.regex_states_used;
            if (remaining == 0) {
                return ctx.refuse(error.InvalidPattern, "schema exceeds maximum compiled 'pattern' state budget ({d})", .{max_schema_regex_states});
            }
            const pattern_nfa = regex.compileWithStateLimit(ctx.arena, pv.string, remaining) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.RegexTooDeep => ctx.refuse(error.InvalidPattern, "string 'pattern' nesting exceeds maximum depth {d}", .{regex.max_parse_depth}),
                else => ctx.refuse(error.InvalidPattern, "string 'pattern' {s} does not compile or exceeds state budget", .{pv.string[0..@min(pv.string.len, 48)]}),
            };
            ctx.pattern_count += 1;
            ctx.regex_states_used += pattern_nfa.stateCount();
            out.str_pattern = pattern_nfa;
        }
        out.str_min = try readCount(ctx, obj, "minLength");
        out.str_max = try readCount(ctx, obj, "maxLength");
        if (out.str_min != null and out.str_max != null and out.str_min.? > out.str_max.?) {
            return ctx.invalid("'minLength' {d} exceeds 'maxLength' {d}", .{ out.str_min.?, out.str_max.? });
        }
    }

    if (types.array) {
        out.arr_min = try readCount(ctx, obj, "minItems");
        out.arr_max = try readCount(ctx, obj, "maxItems");
        if (obj.get("items")) |iv| {
            if (iv == .array) return ctx.unsupported("array 'items' as a list of schemas (tuple form) is not supported", .{});
            const items_node = try parseNode(ctx, iv, depth + 1);
            if (items_node.kind == .never) {
                if ((out.arr_min orelse 0) > 0) return ctx.invalid("'items' is false but 'minItems' is {d}", .{out.arr_min.?});
                out.arr_max = 0;
            } else out.arr_items = items_node;
        }
        if (out.arr_min != null and out.arr_max != null and out.arr_min.? > out.arr_max.?) {
            return ctx.invalid("'minItems' {d} exceeds 'maxItems' {d}", .{ out.arr_min.?, out.arr_max.? });
        }
    }

    if (types.object and (obj.contains("properties") or obj.contains("required") or obj.contains("additionalProperties"))) {
        out.obj_node = try parseEnumObjectSibling(ctx, obj, depth);
    }

    if (types.number or types.integer) {
        out.num_min = readF64(obj, "minimum");
        out.num_max = readF64(obj, "maximum");
        out.num_excl_min = readF64(obj, "exclusiveMinimum");
        out.num_excl_max = readF64(obj, "exclusiveMaximum");
    }

    return out;
}

/// String members compare by decoded value, so they stay decoded; the rest match their canonical text.
fn makeEnum(ctx: *Ctx, obj: std.json.ObjectMap, items: []const std.json.Value, depth: usize) ParseError!*const Node {
    const arena = ctx.arena;
    if (items.len == 0) return ctx.invalid("'enum' lists no value", .{});
    if (items.len > ctx.budget.limit -| ctx.budget.visited) {
        return ctx.failBudget();
    }
    const siblings = try parseEnumSiblings(ctx, obj, depth);
    const prev_track = ctx.track_unsettled;
    const prev_hit = ctx.hit_unsettled;
    ctx.track_unsettled = true;
    ctx.hit_unsettled = false;
    defer {
        ctx.track_unsettled = prev_track;
        ctx.hit_unsettled = prev_hit;
    }

    var strings_list: std.ArrayListUnmanaged([]const u8) = .empty;
    var literals_list: std.ArrayListUnmanaged([]const u8) = .empty;
    for (items) |v| {
        try ctx.consumeVisit();
        if (!try siblings.matches(ctx, v)) continue;
        if (v == .string) {
            const duped = try arena.dupe(u8, v.string);
            errdefer arena.free(duped);
            try strings_list.append(arena, duped);
        } else {
            const lit = try canonicalEnumJson(ctx, v);
            errdefer arena.free(lit);
            try literals_list.append(arena, lit);
        }
    }
    if (strings_list.items.len == 0 and literals_list.items.len == 0) {
        return ctx.allocNode(.{ .kind = .never });
    }
    std.mem.sortUnstable([]const u8, strings_list.items, {}, lessThanBytes);
    std.mem.sortUnstable([]const u8, literals_list.items, {}, lessThanBytes);
    const node = try ctx.allocNode(.{ .kind = .enum_, .enum_strings = strings_list.items, .enum_literals = literals_list.items });
    if (ctx.hit_unsettled) {
        const saved_items = try arena.dupe(std.json.Value, items);
        try ctx.deferred_enums.append(arena, .{
            .node = node,
            .items = saved_items,
            .siblings = siblings,
        });
    }
    return node;
}

/// Re-filter `enum`/`const` nodes whose sibling check touched an in-progress cyclic `$ref` slot
/// (which stood in as `.any` during parsing), iterating to a bounded fixed point now that every
/// `$ref` slot holds its final `Node`.
fn resolveDeferredEnums(ctx: *Ctx) ParseError!void {
    if (ctx.deferred_enums.items.len == 0) return;
    const arena = ctx.arena;
    const prev_track = ctx.track_unsettled;
    ctx.track_unsettled = false;
    defer ctx.track_unsettled = prev_track;

    while (true) {
        var changed = false;
        for (ctx.deferred_enums.items) |*de| {
            if (de.node.kind == .never) continue;
            try ctx.consumeVisit();
            const prev_total = de.node.enum_strings.len + de.node.enum_literals.len;
            var kept: usize = 0;
            for (de.items) |v| {
                try ctx.consumeVisit();
                if (!try de.siblings.matches(ctx, v)) continue;
                de.items[kept] = v;
                kept += 1;
            }
            de.items = de.items[0..kept];
            if (kept == 0) {
                de.node.* = .{ .kind = .never };
                if (prev_total != 0) changed = true;
            } else if (kept < prev_total) {
                var strings_list: std.ArrayListUnmanaged([]const u8) = .empty;
                var literals_list: std.ArrayListUnmanaged([]const u8) = .empty;
                for (de.items) |v| {
                    if (v == .string) {
                        const duped = try arena.dupe(u8, v.string);
                        try strings_list.append(arena, duped);
                    } else {
                        const lit = try canonicalEnumJson(ctx, v);
                        try literals_list.append(arena, lit);
                    }
                }
                std.mem.sortUnstable([]const u8, strings_list.items, {}, lessThanBytes);
                std.mem.sortUnstable([]const u8, literals_list.items, {}, lessThanBytes);
                de.node.* = .{
                    .kind = .enum_,
                    .enum_strings = strings_list.items,
                    .enum_literals = literals_list.items,
                };
                changed = true;
            }
        }
        if (!changed) break;
    }
}

/// Restore container `.never` invariants after deferred cyclic-`$ref` enums settle (before `computeMinDepths`).
fn pruneNeverNodes(arena: std.mem.Allocator, nodes: []*Node) ParseError!void {
    var iter: usize = 0;
    while (iter <= nodes.len) : (iter += 1) {
        var changed = false;
        for (nodes) |n| {
            switch (n.kind) {
                .any_of => {
                    var live: usize = 0;
                    for (n.any_of_options) |opt| {
                        if (opt.kind != .never) live += 1;
                    }
                    if (live == 0) {
                        n.* = .{ .kind = .never };
                        changed = true;
                    } else if (live < n.any_of_options.len) {
                        const kept = try arena.alloc(*const Node, live);
                        var k: usize = 0;
                        for (n.any_of_options) |opt| {
                            if (opt.kind != .never) {
                                kept[k] = opt;
                                k += 1;
                            }
                        }
                        n.any_of_options = kept;
                        changed = true;
                    }
                },
                .array => {
                    if (n.arr_items) |it| {
                        if (it.kind == .never) {
                            if ((n.arr_min_items orelse 0) > 0) {
                                n.* = .{ .kind = .never };
                            } else {
                                n.arr_items = null;
                                n.arr_max_items = 0;
                            }
                            changed = true;
                        }
                    }
                },
                .object => {
                    var must_fail = false;
                    var open: u32 = 0;
                    for (n.obj_properties) |p| {
                        if (p.schema.kind == .never) {
                            if (p.required) must_fail = true;
                        } else {
                            open += 1;
                        }
                    }
                    if (must_fail) {
                        n.* = .{ .kind = .never };
                        changed = true;
                        continue;
                    }
                    if (n.obj_open != open) {
                        n.obj_open = open;
                        changed = true;
                    }
                    if (n.obj_additional) {
                        if (n.obj_additional_schema) |s| {
                            if (s.kind == .never) {
                                n.obj_additional = false;
                                n.obj_additional_schema = null;
                                changed = true;
                            }
                        }
                    }
                },
                else => {},
            }
        }
        if (!changed) break;
    }
}

fn canonicalEnumJson(ctx: *Ctx, value: std.json.Value) ParseError![]const u8 {
    return canonicalJson(ctx, value) catch |err| return switch (err) {
        error.InvalidSchema => if (ctx.budget.exhausted() or (ctx.detail != null and ctx.detail.?.len > 0))
            error.InvalidSchema
        else
            ctx.invalid("an 'enum' value nests deeper than {d}", .{max_schema_depth}),
        else => err,
    };
}

/// Render a `std.json.Value` to canonical JSON text (no extraneous whitespace).
/// Used so the grammar can prefix-match against allowed enum/const literals byte-by-byte.
fn canonicalJson(ctx: *Ctx, value: std.json.Value) ParseError![]const u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(ctx.arena);
    try writeCanonical(ctx, &buf, value, 0);
    return try buf.toOwnedSlice(ctx.arena);
}

fn writeCanonical(ctx: *Ctx, buf: *std.ArrayListUnmanaged(u8), value: std.json.Value, depth: usize) ParseError!void {
    const arena = ctx.arena;
    try ctx.consumeVisit();
    if (depth > max_schema_depth) return error.InvalidSchema;
    switch (value) {
        .null => try buf.appendSlice(arena, "null"),
        .bool => |b| try buf.appendSlice(arena, if (b) "true" else "false"),
        .integer => |i| {
            try buf.print(arena, "{d}", .{i});
        },
        .number_string => |s| try buf.appendSlice(arena, s),
        .float => |f| {
            if (!std.math.isFinite(f)) return error.InvalidSchema;
            const norm: f64 = if (f == 0.0) 0.0 else f;
            try buf.print(arena, "{d}", .{norm});
        },
        .string => |s| try writeJsonString(arena, buf, s),
        .array => |arr| {
            if (arr.items.len > ctx.budget.limit -| ctx.budget.visited) {
                return ctx.failBudget();
            }
            try buf.append(arena, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try buf.append(arena, ',');
                try writeCanonical(ctx, buf, item, depth + 1);
            }
            try buf.append(arena, ']');
        },
        .object => |o| {
            if (o.count() > ctx.budget.limit -| ctx.budget.visited) {
                return ctx.failBudget();
            }
            try buf.append(arena, '{');
            // Sorted keys for deterministic output
            var keys = arena.alloc([]const u8, o.count()) catch return error.OutOfMemory;
            defer arena.free(keys);
            var it = o.iterator();
            var i: usize = 0;
            while (it.next()) |entry| : (i += 1) keys[i] = entry.key_ptr.*;
            std.mem.sortUnstable([]const u8, keys, {}, lessThanBytes);
            for (keys, 0..) |k, j| {
                if (j > 0) try buf.append(arena, ',');
                try writeJsonString(arena, buf, k);
                try buf.append(arena, ':');
                try writeCanonical(ctx, buf, o.get(k).?, depth + 1);
            }
            try buf.append(arena, '}');
        },
    }
}

fn writeJsonString(arena: std.mem.Allocator, buf: *std.ArrayListUnmanaged(u8), s: []const u8) ParseError!void {
    try buf.append(arena, '"');
    for (s) |c| {
        switch (c) {
            '"' => try buf.appendSlice(arena, "\\\""),
            '\\' => try buf.appendSlice(arena, "\\\\"),
            '\n' => try buf.appendSlice(arena, "\\n"),
            '\r' => try buf.appendSlice(arena, "\\r"),
            '\t' => try buf.appendSlice(arena, "\\t"),
            0...8, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const n = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{c}) catch unreachable;
                try buf.appendSlice(arena, n);
            },
            else => try buf.append(arena, c),
        }
    }
    try buf.append(arena, '"');
}

/// A count keyword (`minLength`, `maxItems`, ...): a whole number that fits u32, in any spelling the JSON reader
/// gives; anything else is refused by name rather than dropped or wrapped.
fn readCount(ctx: *Ctx, obj: std.json.ObjectMap, key: []const u8) ParseError!?u32 {
    const v = obj.get(key) orelse return null;
    const n: ?u32 = switch (v) {
        .integer => |i| std.math.cast(u32, i),
        .float => |f| wholeU32(f),
        .number_string => |s| std.fmt.parseInt(u32, s, 10) catch if (std.fmt.parseFloat(f64, s)) |f| wholeU32(f) else |_| null,
        else => null,
    };
    return n orelse ctx.invalid("'{s}' must be a whole number from 0 to {d}", .{ key, std.math.maxInt(u32) });
}

fn wholeU32(f: f64) ?u32 {
    if (!(f >= 0 and f <= std.math.maxInt(u32)) or @floor(f) != f) return null;
    return @intFromFloat(f);
}

fn readF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn parseStr(gpa: std.mem.Allocator, src: []const u8) !Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return parse(gpa, v.value);
}

test "parse simple object schema with required" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.object, s.root.kind);
    try testing.expectEqual(@as(usize, 1), s.root.obj_properties.len);
    try testing.expectEqualStrings("name", s.root.obj_properties[0].name);
    try testing.expect(s.root.obj_properties[0].required);
    try testing.expectEqual(Kind.string, s.root.obj_properties[0].schema.kind);
    try testing.expect(!s.root.obj_additional);
}

test "additionalProperties defaults to false (OpenAI strict)" {
    var s = try parseStr(testing.allocator, "{\"type\":\"object\"}");
    defer s.deinit();
    try testing.expect(!s.root.obj_additional);
}

test "additionalProperties:true is honored" {
    var s = try parseStr(testing.allocator, "{\"type\":\"object\",\"additionalProperties\":true}");
    defer s.deinit();
    try testing.expect(s.root.obj_additional);
}

test "anyOf becomes any_of node" {
    var s = try parseStr(testing.allocator,
        \\{"anyOf":[{"type":"string"},{"type":"null"}]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.any_of, s.root.kind);
    try testing.expectEqual(@as(usize, 2), s.root.any_of_options.len);
    try testing.expectEqual(Kind.string, s.root.any_of_options[0].kind);
    try testing.expectEqual(Kind.null_, s.root.any_of_options[1].kind);
}

test "type as array compiles to any_of" {
    var s = try parseStr(testing.allocator,
        \\{"type":["string","null"]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.any_of, s.root.kind);
    try testing.expectEqual(@as(usize, 2), s.root.any_of_options.len);
}

test "enum strings stay decoded and the other values render to canonical JSON, each sorted" {
    var s = try parseStr(testing.allocator,
        \\{"enum":["text","cruise_cards",42,true,null,"\u00e9",{"b":1,"a":[2]}]}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.enum_, s.root.kind);
    const strings = [_][]const u8{ "cruise_cards", "text", "\u{e9}" };
    try testing.expectEqual(strings.len, s.root.enum_strings.len);
    for (strings, s.root.enum_strings) |want, got| try testing.expectEqualStrings(want, got);
    const literals = [_][]const u8{ "42", "null", "true", "{\"a\":[2],\"b\":1}" };
    try testing.expectEqual(literals.len, s.root.enum_literals.len);
    for (literals, s.root.enum_literals) |want, got| try testing.expectEqualStrings(want, got);
}

test "const collapses to single-element enum" {
    var s = try parseStr(testing.allocator, "{\"const\":\"hello\"}");
    defer s.deinit();
    try testing.expectEqual(Kind.enum_, s.root.kind);
    try testing.expectEqual(@as(usize, 1), s.root.enum_strings.len);
    try testing.expectEqualStrings("hello", s.root.enum_strings[0]);
    try testing.expectEqual(@as(usize, 0), s.root.enum_literals.len);
}

test "string constraints are captured" {
    var s = try parseStr(testing.allocator,
        \\{"type":"string","minLength":2,"maxLength":10}
    );
    defer s.deinit();
    try testing.expectEqual(@as(?u32, 2), s.root.str_min_len);
    try testing.expectEqual(@as(?u32, 10), s.root.str_max_len);
}

test "number constraints are captured" {
    var s = try parseStr(testing.allocator,
        \\{"type":"number","minimum":0,"exclusiveMaximum":1}
    );
    defer s.deinit();
    try testing.expectEqual(@as(?f64, 0), s.root.num_min);
    try testing.expectEqual(@as(?f64, 1), s.root.num_excl_max);
}

test "array with items schema" {
    var s = try parseStr(testing.allocator,
        \\{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.array, s.root.kind);
    try testing.expect(s.root.arr_items != null);
    try testing.expectEqual(Kind.integer, s.root.arr_items.?.kind);
    try testing.expectEqual(@as(?u32, 1), s.root.arr_min_items);
    try testing.expectEqual(@as(?u32, 3), s.root.arr_max_items);
}

test "properties are sorted alphabetically" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"number"},"m":{"type":"boolean"}}}
    );
    defer s.deinit();
    try testing.expectEqual(@as(usize, 3), s.root.obj_properties.len);
    try testing.expectEqualStrings("a", s.root.obj_properties[0].name);
    try testing.expectEqualStrings("m", s.root.obj_properties[1].name);
    try testing.expectEqualStrings("z", s.root.obj_properties[2].name);
}

test "nested cruise-app-style schema" {
    const src =
        \\{
        \\  "type":"object",
        \\  "properties":{
        \\    "blocks":{
        \\      "type":"array",
        \\      "items":{
        \\        "anyOf":[
        \\          {"type":"object","properties":{"type":{"enum":["text"]},"content":{"type":"string"}},"required":["type","content"],"additionalProperties":false}
        \\        ]
        \\      }
        \\    }
        \\  },
        \\  "required":["blocks"],
        \\  "additionalProperties":false
        \\}
    ;
    var s = try parseStr(testing.allocator, src);
    defer s.deinit();
    try testing.expectEqual(Kind.object, s.root.kind);
    try testing.expectEqual(@as(usize, 1), s.root.obj_properties.len);
    const blocks = s.root.obj_properties[0].schema;
    try testing.expectEqual(Kind.array, blocks.kind);
    const item = blocks.arr_items.?;
    try testing.expectEqual(Kind.any_of, item.kind);
    try testing.expectEqual(@as(usize, 1), item.any_of_options.len);
    const text_opt = item.any_of_options[0];
    try testing.expectEqual(Kind.object, text_opt.kind);
    // Type discriminator should be an enum
    var found_type = false;
    for (text_opt.obj_properties) |p| {
        if (std.mem.eql(u8, p.name, "type")) {
            found_type = true;
            try testing.expectEqual(Kind.enum_, p.schema.kind);
            try testing.expectEqualStrings("text", p.schema.enum_strings[0]);
        }
    }
    try testing.expect(found_type);
}

test "boolean schema true => any" {
    const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, "true", .{});
    defer v.deinit();
    var s = try parse(testing.allocator, v.value);
    defer s.deinit();
    try testing.expectEqual(Kind.any, s.root.kind);
}

test "unsupported tuple-form items returns error" {
    const result = parseStr(testing.allocator,
        \\{"type":"array","items":[{"type":"string"},{"type":"number"}]}
    );
    try testing.expectError(error.UnsupportedConstruct, result);
}

test "a schema the parser refuses names the construct" {
    const Case = struct { schema: []const u8, err: ParseError, names: []const u8 };
    const cases = [_]Case{
        .{ .schema = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"nonsense\"}}}", .err = error.UnsupportedConstruct, .names = "type 'nonsense'" },
        .{ .schema = "{\"type\":\"array\",\"items\":[{\"type\":\"string\"}]}", .err = error.UnsupportedConstruct, .names = "tuple" },
        .{ .schema = "{\"type\":\"string\",\"pattern\":\"(\"}", .err = error.InvalidPattern, .names = "pattern" },
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.schema, .{});
        defer v.deinit();
        var detail: Detail = .{};
        try testing.expectError(c.err, parseExplained(testing.allocator, v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), c.names) != null);
    }
}

test "schema nesting beyond the depth limit is refused, ordinary depth parses" {
    const a = testing.allocator;
    const deep = max_schema_depth + 8;
    var src: std.ArrayListUnmanaged(u8) = .empty;
    defer src.deinit(a);
    for (0..deep) |_| try src.appendSlice(a, "{\"type\":\"array\",\"items\":");
    try src.appendSlice(a, "{\"type\":\"string\"}");
    for (0..deep) |_| try src.append(a, '}');
    try testing.expectError(error.InvalidSchema, parseStr(a, src.items));

    var ok: std.ArrayListUnmanaged(u8) = .empty;
    defer ok.deinit(a);
    for (0..16) |_| try ok.appendSlice(a, "{\"type\":\"array\",\"items\":");
    try ok.appendSlice(a, "{\"type\":\"string\"}");
    for (0..16) |_| try ok.append(a, '}');
    var s = try parseStr(a, ok.items);
    s.deinit();
}

test "$ref resolves through $defs and definitions; a recursive ref points back at its target" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{
        \\  "a":{"$ref":"#/$defs/A"},"b":{"$ref":"#/definitions/B"},"self":{"$ref":"#"},
        \\  "remote":{"$ref":"https://example.com/x.json"}},
        \\ "$defs":{"A":{"type":"string"}},"definitions":{"B":{"type":"integer"}}}
    );
    defer s.deinit();
    const props = s.root.obj_properties; // sorted: a, b, remote, self
    try testing.expectEqual(Kind.string, props[0].schema.kind);
    try testing.expectEqual(Kind.integer, props[1].schema.kind);
    try testing.expectEqual(Kind.any, props[2].schema.kind);
    try testing.expectEqual(s.root, props[3].schema);
    try testing.expect(std.mem.indexOf(u8, s.relaxed.?, "https://example.com/x.json") != null);
}

test "a $ref chain that never reaches a schema relaxes to any" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"loop":{"$ref":"#/$defs/A"}},"$defs":{"A":{"$ref":"#/$defs/A"}}}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.any, s.root.obj_properties[0].schema.kind);
    try testing.expect(std.mem.indexOf(u8, s.relaxed.?, "never reaches a schema") != null);
}

test "a JSON pointer keeps an unknown ~ escape and decodes ~0 and ~1" {
    var s = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"a":{"$ref":"#/$defs/a~1b"},"c":{"$ref":"#/$defs/t~0"},"d":{"$ref":"#/$defs/x~2"}},
        \\ "$defs":{"a/b":{"type":"string"},"t~":{"type":"integer"},"x~2":{"type":"boolean"}}}
    );
    defer s.deinit();
    try testing.expectEqual(Kind.string, s.root.obj_properties[0].schema.kind);
    try testing.expectEqual(Kind.integer, s.root.obj_properties[1].schema.kind);
    try testing.expectEqual(Kind.boolean, s.root.obj_properties[2].schema.kind);
    try testing.expectEqual(@as(?[]const u8, null), s.relaxed);
}

test "a JSON pointer enforces RFC 6901 leading slash and preserves empty-string keys" {
    // "#/" addresses the empty-string key at root, "#//a" addresses root[""]["a"], "#/a/" addresses root["a"][""],
    // and "~01" decodes in RFC 6901 order to "~1" rather than "/".
    var ok = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"empty_root":{"$ref":"#/"},"nested_empty":{"$ref":"#//a"},"trailing_empty":{"$ref":"#/a/"},"tilde_order":{"$ref":"#/$defs/~01"}},
        \\ "":{"type":"string","a":{"type":"integer"}},
        \\ "a":{"":{"type":"boolean"}},
        \\ "$defs":{"~1":{"type":"number"},"/":{"type":"string"}}}
    );
    defer ok.deinit();
    try testing.expectEqual(Kind.string, ok.root.obj_properties[0].schema.kind);
    try testing.expectEqual(Kind.integer, ok.root.obj_properties[1].schema.kind);
    try testing.expectEqual(Kind.number, ok.root.obj_properties[2].schema.kind);
    try testing.expectEqual(Kind.boolean, ok.root.obj_properties[3].schema.kind);
    try testing.expectEqual(@as(?[]const u8, null), ok.relaxed);

    // "#foo" lacks the leading '/' required by RFC 6901 and must not resolve root["foo"].
    var bad = try parseStr(testing.allocator,
        \\{"type":"object","properties":{"x":{"$ref":"#foo"}},"foo":{"type":"string"}}
    );
    defer bad.deinit();
    try testing.expectEqual(Kind.any, bad.root.obj_properties[0].schema.kind);
    try testing.expect(bad.relaxed != null);
    try testing.expect(std.mem.indexOf(u8, bad.relaxed.?, "#foo") != null);
}

// A schema no value can meet, or a bound past what the IR holds, is refused by name: the grammar would otherwise
// reach a state with no legal byte, or enforce a different number than the client sent.
test "a schema no value meets, or a bound out of range, is refused by name" {
    const Case = struct { schema: []const u8, names: []const u8 };
    const cases = [_]Case{
        .{ .schema = "false", .names = "false" },
        .{ .schema = "{\"type\":\"string\",\"maxLength\":4294967296}", .names = "'maxLength'" },
        .{ .schema = "{\"type\":\"string\",\"maxLength\":99999999999999999999}", .names = "'maxLength'" },
        .{ .schema = "{\"type\":\"string\",\"maxLength\":-1}", .names = "'maxLength'" },
        .{ .schema = "{\"type\":\"string\",\"minLength\":2.5}", .names = "'minLength'" },
        .{ .schema = "{\"type\":\"array\",\"maxItems\":\"3\"}", .names = "'maxItems'" },
        .{ .schema = "{\"type\":\"string\",\"minLength\":3,\"maxLength\":2}", .names = "'minLength'" },
        .{ .schema = "{\"type\":\"array\",\"minItems\":2,\"maxItems\":1}", .names = "'minItems'" },
        .{ .schema = "{\"type\":\"array\",\"items\":false,\"minItems\":1}", .names = "'items'" },
        .{ .schema = "{\"type\":\"object\",\"properties\":{},\"required\":[\"b\"]}", .names = "'b'" },
        .{ .schema = "{\"type\":\"object\",\"required\":[\"b\"],\"additionalProperties\":false}", .names = "'b'" },
        .{ .schema = "{\"type\":\"object\",\"properties\":{\"x\":false},\"required\":[\"x\"]}", .names = "'x'" },
        .{ .schema = "{\"enum\":[]}", .names = "'enum'" },
        .{ .schema = "{\"anyOf\":[false]}", .names = "'anyOf'" },
        .{ .schema = "{\"type\":[]}", .names = "'type'" },
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.schema, .{});
        defer v.deinit();
        var detail: Detail = .{};
        const got = parseExplained(testing.allocator, v.value, &detail);
        if (got) |s| {
            var owned = s;
            owned.deinit();
        } else |_| {}
        errdefer std.debug.print("\nschema {s}: detail '{s}'\n", .{ c.schema, detail.text() });
        try testing.expect(std.meta.isError(got));
        try testing.expect(std.mem.indexOf(u8, detail.text(), c.names) != null);
    }
}

test "a bound spelled as a whole float or as the client's digits is read" {
    for ([_]std.json.ParseOptions{ .{}, .{ .parse_numbers = false } }) |opts| {
        const v = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"type\":\"string\",\"minLength\":1.0,\"maxLength\":4294967295}", opts);
        defer v.deinit();
        var s = try parse(testing.allocator, v.value);
        defer s.deinit();
        try testing.expectEqual(@as(?u32, 1), s.root.str_min_len);
        try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), s.root.str_max_len);
    }
}

test "25-level nested duplicate type array parses in bounded time and memory (M-43)" {
    const a = testing.allocator;
    // Exact 25-level nested {"type":["object","object"],"properties":{"a":...}} (~1.3 KiB)
    // previously exploded to 2^25 (~33.5M) parses and ~9 GiB RAM.
    var src: std.ArrayListUnmanaged(u8) = .empty;
    defer src.deinit(a);
    const levels: usize = 25;
    for (0..levels) |_| {
        try src.appendSlice(a, "{\"type\":[\"object\",\"object\"],\"properties\":{\"a\":");
    }
    try src.appendSlice(a, "{\"type\":\"string\"}");
    for (0..levels) |_| try src.appendSlice(a, "}}");

    const parsed = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
    defer parsed.deinit();

    // Bounded 256 KiB buffer catches any exponential allocation immediately without blowing host RAM.
    const cap_buf = try a.alloc(u8, 256 * 1024);
    defer a.free(cap_buf);
    var fba = std.heap.FixedBufferAllocator.init(cap_buf);

    const t0 = std.Io.Clock.awake.now(testing.io);
    var s = try parse(fba.allocator(), parsed.value);
    defer s.deinit();
    const elapsed_ns = t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds();

    try testing.expect(elapsed_ns < 5 * std.time.ns_per_ms);
    try testing.expect(fba.end_index < 64 * 1024);
    // Deduplicating ["object","object"] collapses to a single object node chain of depth 25.
    var cur = s.root;
    for (0..levels) |_| {
        try testing.expectEqual(Kind.object, cur.kind);
        try testing.expectEqual(@as(usize, 1), cur.obj_properties.len);
        cur = cur.obj_properties[0].schema;
    }
    try testing.expectEqual(Kind.string, cur.kind);
}

test "schema pattern count, cumulative regex state budget, and deep regex nesting are refused (M-88, M-05)" {
    const a = testing.allocator;

    // 1. Pattern count cap: 65 distinct properties each with a tiny pattern.
    {
        var src: std.ArrayListUnmanaged(u8) = .empty;
        defer src.deinit(a);
        try src.appendSlice(a, "{\"type\":\"object\",\"properties\":{");
        for (0..65) |i| {
            if (i > 0) try src.append(a, ',');
            try src.print(a, "\"p{d}\":{{\"type\":\"string\",\"pattern\":\"[a-z]+\"}}", .{i});
        }
        try src.appendSlice(a, "}}");
        const v = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
        defer v.deinit();
        var detail: Detail = .{};
        try testing.expectError(error.InvalidPattern, parseExplained(a, v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), "pattern") != null);
    }

    // 2. Cumulative regex state budget across patterns: 5 * a{1000} = 10,000 states > 8,192.
    {
        var src: std.ArrayListUnmanaged(u8) = .empty;
        defer src.deinit(a);
        try src.appendSlice(a, "{\"type\":\"object\",\"properties\":{");
        for (0..5) |i| {
            if (i > 0) try src.append(a, ',');
            try src.print(a, "\"p{d}\":{{\"type\":\"string\",\"pattern\":\"a{{1000}}\"}}", .{i});
        }
        try src.appendSlice(a, "}}");
        const v = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
        defer v.deinit();
        var detail: Detail = .{};
        try testing.expectError(error.InvalidPattern, parseExplained(a, v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), "pattern") != null);
    }

    // 3. Deeply nested regex pattern inside schema is refused cleanly as InvalidPattern.
    {
        var src: std.ArrayListUnmanaged(u8) = .empty;
        defer src.deinit(a);
        try src.appendSlice(a, "{\"type\":\"string\",\"pattern\":\"");
        for (0..1000) |_| try src.append(a, '(');
        try src.appendSlice(a, "\"}");
        const v = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
        defer v.deinit();
        var detail: Detail = .{};
        try testing.expectError(error.InvalidPattern, parseExplained(a, v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), "pattern") != null);
    }

    // 4. Anchored/hex/unicode patterns compile cleanly; unsupported backreferences are refused (M-03).
    {
        var ok_schema = try parseStr(a, "{\"type\":\"string\",\"pattern\":\"^[\\\\x41-\\\\x5a]\\\\u00e9+$\"}");
        defer ok_schema.deinit();
        try testing.expect(ok_schema.root.str_pattern != null);
        try testing.expect(try regex.match(a, ok_schema.root.str_pattern.?, "A\xc3\xa9\xc3\xa9"));
        try testing.expect(!try regex.match(a, ok_schema.root.str_pattern.?, "a\xc3\xa9"));

        const bad_v = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"string\",\"pattern\":\"(a)\\\\1\"}", .{});
        defer bad_v.deinit();
        var detail: Detail = .{};
        try testing.expectError(error.InvalidPattern, parseExplained(a, bad_v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), "pattern") != null);
    }
}

test "type list length cap and global SchemaVisitBudget refuse adversarial branching schemas (M-43)" {
    const a = testing.allocator;

    // Raw type array exceeding max_type_list_len is refused even if entries are valid strings.
    {
        var src: std.ArrayListUnmanaged(u8) = .empty;
        defer src.deinit(a);
        try src.appendSlice(a, "{\"type\":[");
        for (0..max_type_list_len + 1) |i| {
            if (i > 0) try src.append(a, ',');
            try src.appendSlice(a, "\"string\"");
        }
        try src.appendSlice(a, "]}");
        const v = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
        defer v.deinit();
        var detail: Detail = .{};
        try testing.expectError(error.InvalidSchema, parseExplained(a, v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), "'type'") != null);
    }

    // Wide schema exceeding max_schema_visits is refused cleanly by SchemaVisitBudget.
    {
        var src: std.ArrayListUnmanaged(u8) = .empty;
        defer src.deinit(a);
        try src.appendSlice(a, "{\"type\":\"object\",\"properties\":{");
        for (0..max_schema_visits + 16) |i| {
            if (i > 0) try src.append(a, ',');
            try src.print(a, "\"k{d}\":{{\"type\":\"integer\"}}", .{i});
        }
        try src.appendSlice(a, "}}");
        const v = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
        defer v.deinit();
        var detail: Detail = .{};
        const t0 = std.Io.Clock.awake.now(testing.io);
        try testing.expectError(error.InvalidSchema, parseExplained(a, v.value, &detail));
        const elapsed_ns = t0.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds();
        try testing.expect(elapsed_ns < 50 * std.time.ns_per_ms);
        try testing.expect(std.mem.indexOf(u8, detail.text(), "budget") != null);
    }

    // Large object inside `const`/`enum` fails budget pre-check BEFORE allocating/sorting all keys.
    {
        var src: std.ArrayListUnmanaged(u8) = .empty;
        defer src.deinit(a);
        try src.appendSlice(a, "{\"const\":{");
        for (0..max_schema_visits + 64) |i| {
            if (i > 0) try src.append(a, ',');
            try src.print(a, "\"k{d}\":1", .{i});
        }
        try src.appendSlice(a, "}}");
        const v = try std.json.parseFromSlice(std.json.Value, a, src.items, .{});
        defer v.deinit();
        // A 4 KiB buffer is far smaller than arena.alloc([]const u8, 4160) (~66 KiB), so
        // pre-checking the budget before allocating returns InvalidSchema rather than OutOfMemory.
        var small_buf: [4 * 1024]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&small_buf);
        var detail: Detail = .{};
        try testing.expectError(error.InvalidSchema, parseExplained(fba.allocator(), v.value, &detail));
        try testing.expect(std.mem.indexOf(u8, detail.text(), "budget") != null);
    }

    // Unsatisfiable recursive container cycles requiring > max_schema_depth frames are refused at parse time.
    {
        for ([_][]const u8{
            "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"},\"minItems\":1}",
            "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"}},\"required\":[\"c\"]}",
        }) |bad_schema| {
            const v = try std.json.parseFromSlice(std.json.Value, a, bad_schema, .{});
            defer v.deinit();
            var detail: Detail = .{};
            const got = parseExplained(a, v.value, &detail);
            if (got) |s| {
                var owned = s;
                owned.deinit();
            } else |_| {}
            try testing.expectError(error.InvalidSchema, got);
            try testing.expect(std.mem.indexOf(u8, detail.text(), "nesting") != null);
        }
    }
}

test "R5C-05: computeMinDepths tracks container depth through anyOf/oneOf and rejects unsatisfiable recursive unions" {
    const a = testing.allocator;
    // 1. Unsatisfiable recursive anyOf cycle must be rejected at parse time just like direct object/array cycles.
    {
        const bad = "{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"}},\"required\":[\"c\"]}]}";
        const v = try std.json.parseFromSlice(std.json.Value, a, bad, .{});
        defer v.deinit();
        var detail: Detail = .{};
        const got = parseExplained(a, v.value, &detail);
        if (got) |s| {
            var owned = s;
            owned.deinit();
            return error.UnsatisfiableAnyOfAccepted;
        } else |err| {
            try testing.expectEqual(error.InvalidSchema, err);
        }
    }
    // 2. Container-only anyOf (`object` | `array`) must report min_depth >= 1 (so a parent requiring it has min_depth >= 2).
    {
        const s_str =
            \\{"type":"object","properties":{"c":{"$ref":"#"},"meta":{"anyOf":[{"type":"object","additionalProperties":false},{"type":"array"}]}},"required":["meta"],"additionalProperties":false}
        ;
        var s = try parseStr(a, s_str);
        defer s.deinit();
        try testing.expect(s.root.min_depth >= 2);
    }
}

test "writeCanonical normalizes negative zero and rejects non-finite floats" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var ctx: Ctx = .{ .arena = arena.allocator(), .root = .null };
    try testing.expectEqualStrings("0", try canonicalJson(&ctx, .{ .float = -0.0 }));
    try testing.expectEqualStrings("0", try canonicalJson(&ctx, .{ .float = 0.0 }));
    for ([_]f64{ std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64) }) |bad| {
        try testing.expectEqual(error.InvalidSchema, blk: {
            if (canonicalJson(&ctx, .{ .float = bad })) |_| break :blk error.TestExpectedError else |err| break :blk err;
        });
    }
}
