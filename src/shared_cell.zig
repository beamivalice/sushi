//! Cross-unit process-wide state cells for `-Dunits` builds.
//!
//! Under `-Dunits`, each `.o` compile unit builds its own copy of every reachable Zig global.
//! Process-wide mutable state that multiple units read or mutate (log sinks, error latches,
//! runtime flags, telemetry counters) must live in a single owner unit and be reached by
//! consumer units through an exported C-ABI address accessor.
//!
//! Design invariants:
//! - Single-unit / owner (`!in_unit`): `get()` returns `&storage` directly (zero runtime overhead),
//!   and exports a C-ABI accessor `sushi_shared_<name>_<layout_hash>` (or `sushi_shared_tls_...`).
//! - Consumer unit (`in_unit`): `get()` resolves the owner's storage pointer via `@extern` (cached
//!   in a monotonic atomic pointer for `Shared`; uncached per-call for `SharedThreadLocal` so each
//!   thread gets its own TLS slot from the owner unit).
//! - ABI safety: `layoutHash(T)` hashes `T`'s size, alignment, bit-size, and recursive type/field
//!   layout into the exported symbol name, so any cross-unit struct layout skew fails at link time
//!   rather than silently corrupting memory.
//! - Dead-strip safety: `keep()` / `keepAll(...)` forces semantic analysis of `@export` and calls
//!   `std.mem.doNotOptimizeAway` on the accessor and storage in the owner unit so `ReleaseFast`
//!   and Mach-O dead-stripping never discard cells that only consumer units call.

const std = @import("std");
const builtin = @import("builtin");

/// True when the active root is compiled under `-Dunits=true` (including test binaries that
/// link precompiled `*_test.o` units via `root.unit_split`).
/// Kept free of `unit_split` / `build_options` imports so standalone leaves (e.g. `sushibar`)
/// can import `shared_cell.zig` without pulling `build_options`.
pub fn unitsEnabled() bool {
    const root = @import("root");
    if (@hasDecl(root, "sushi_test_units")) return true;
    if (@hasDecl(root, "unit_split")) return root.unit_split.units_enabled;
    if (builtin.is_test) return false;
    return @hasDecl(root, "sushi_unit");
}

/// True when compiled into a non-host compile unit whose root declares `pub const sushi_unit = ...;`
/// under `-Dunits=true`. Single-unit builds (`-Dunits=false`), tests, and the `.host` unit
/// (`!@hasDecl(root, "sushi_unit")`) have `in_unit == false`.
pub const in_unit: bool = unitsEnabled() and @hasDecl(@import("root"), "sushi_unit");

/// Deterministic 64-bit FNV-1a layout hash of `T` (size, alignment, bit-size, type kind, and
/// recursive field/element layout). Embedded into exported symbol names so mismatched layouts
/// between `.o` units fail at link time.
pub fn layoutHash(comptime T: type) u64 {
    @setEvalBranchQuota(500_000);
    var h: u64 = 0xcbf29ce484222325;
    hashType(&h, T, 0);
    return h;
}

/// Lightweight cross-unit type-identity hash (`@typeName` with unit-prefix and Sema-suffix
/// sanitization + `@sizeOf` + `@alignOf` + top-level struct field names and type names,
/// non-recursive). Used by `OpaqueBox` to avoid deep recursive layout hashing across `.o` units
/// while keeping identical hashes across compilation units.
pub fn typeIdentityHash(comptime T: type) u64 {
    @setEvalBranchQuota(50_000);
    var h: u64 = 0xcbf29ce484222325;
    fnvMixTypeName(&h, @typeName(T));
    const info = @typeInfo(T);
    if (comptime T != anyopaque and info != .@"opaque" and info != .@"fn") {
        fnvMixInt(&h, @sizeOf(T));
        fnvMixInt(&h, @alignOf(T));
    }
    if (info == .@"struct") {
        fnvMixInt(&h, info.@"struct".field_names.len);
        inline for (info.@"struct".field_names, info.@"struct".field_types) |fname, ftype| {
            fnvMixBytes(&h, fname);
            fnvMixTypeName(&h, @typeName(ftype));
        }
    }
    return h;
}

const max_hash_depth: usize = 6;

fn fnvMixBytes(h: *u64, bytes: []const u8) void {
    for (bytes) |b| {
        h.* ^= b;
        h.* *%= 0x100000001b3;
    }
    // Domain separator so adjacent variable-length strings cannot alias.
    h.* ^= 0xff;
    h.* *%= 0x100000001b3;
}

/// Mixes a `@typeName` string after stripping unit-dependent module prefixes (`tensor_host.`, `root.`)
/// and per-CU Sema numeric suffixes (`__opaque_1234`, `__struct_5678`, `__union_...`, `__enum_...`,
/// `__anon_...`) so identical types across separate `.o` units hash identically.
fn fnvMixTypeName(h: *u64, name: []const u8) void {
    var i: usize = 0;
    while (i < name.len) {
        const ch = name[i];
        // Strip unit-dependent module prefixes at identifier boundaries.
        if ((ch == 't' or ch == 'r') and (i == 0 or switch (name[i - 1]) {
            '(', ',', ' ', '*', '?', ']', ':' => true,
            else => false,
        })) {
            if (ch == 't' and std.mem.startsWith(u8, name[i..], "tensor_host.")) {
                i += "tensor_host.".len;
                continue;
            }
            if (ch == 'r' and std.mem.startsWith(u8, name[i..], "root.")) {
                i += "root.".len;
                continue;
            }
        }
        // Strip per-CU Sema numeric suffixes after `__opaque_`, `__struct_`, `__union_`, `__enum_`, `__anon_`.
        if (ch == '_' and i + 1 < name.len and name[i + 1] == '_') {
            const rest = name[i..];
            const tag_len: usize = if (std.mem.startsWith(u8, rest, "__opaque_"))
                "__opaque_".len
            else if (std.mem.startsWith(u8, rest, "__struct_"))
                "__struct_".len
            else if (std.mem.startsWith(u8, rest, "__union_"))
                "__union_".len
            else if (std.mem.startsWith(u8, rest, "__enum_"))
                "__enum_".len
            else if (std.mem.startsWith(u8, rest, "__anon_"))
                "__anon_".len
            else
                0;
            if (tag_len != 0) {
                for (rest[0..tag_len]) |b| {
                    h.* ^= b;
                    h.* *%= 0x100000001b3;
                }
                i += tag_len;
                while (i < name.len and name[i] >= '0' and name[i] <= '9') : (i += 1) {}
                continue;
            }
        }
        h.* ^= ch;
        h.* *%= 0x100000001b3;
        i += 1;
    }
    h.* ^= 0xff;
    h.* *%= 0x100000001b3;
}

fn fnvMixInt(h: *u64, val: u64) void {
    var v = val;
    var i: usize = 0;
    while (i < 8) : (i += 1) {
        h.* ^= @as(u8, @truncate(v));
        h.* *%= 0x100000001b3;
        v >>= 8;
    }
}

fn hashType(h: *u64, comptime T: type, comptime depth: usize) void {
    const info = @typeInfo(T);
    fnvMixBytes(h, @tagName(info));

    if (comptime T != anyopaque and info != .@"opaque" and info != .@"fn") {
        fnvMixInt(h, @sizeOf(T));
        fnvMixInt(h, @alignOf(T));
        const has_bit_size = switch (info) {
            .bool, .int, .float, .vector => true,
            .@"struct" => |s| s.layout == .@"packed",
            .@"union" => |u| u.layout == .@"packed",
            else => false,
        };
        if (has_bit_size) fnvMixInt(h, @bitSizeOf(T));
    }

    if (depth >= max_hash_depth) {
        fnvMixTypeName(h, @typeName(T));
        return;
    }

    switch (info) {
        .bool, .void, .noreturn, .type, .comptime_int, .comptime_float, .undefined, .null, .enum_literal => {},
        .int => |i| {
            fnvMixBytes(h, @tagName(i.signedness));
            fnvMixInt(h, i.bits);
        },
        .float => |f| {
            fnvMixInt(h, f.bits);
        },
        .pointer => |p| {
            fnvMixBytes(h, @tagName(p.size));
            fnvMixInt(h, p.attrs.@"align" orelse 0);
            fnvMixInt(h, @intFromBool(p.attrs.@"const"));
            fnvMixInt(h, @intFromBool(p.attrs.@"volatile"));
            fnvMixInt(h, @intFromBool(p.attrs.@"allowzero"));
            fnvMixInt(h, @intFromBool(p.sentinel_ptr != null));
            // Hash pointee by sanitized name + size/align (when sized) to avoid infinite cycles on
            // self-referential structs (`struct { next: ?*Self }`).
            fnvMixTypeName(h, @typeName(p.child));
            const child_info = @typeInfo(p.child);
            if (comptime p.child != anyopaque and child_info != .@"opaque" and child_info != .@"fn") {
                fnvMixInt(h, @sizeOf(p.child));
                fnvMixInt(h, @alignOf(p.child));
            }
        },
        .array => |a| {
            fnvMixInt(h, a.len);
            fnvMixInt(h, @intFromBool(a.sentinel_ptr != null));
            hashType(h, a.child, depth + 1);
        },
        .vector => |v| {
            fnvMixInt(h, v.len);
            hashType(h, v.child, depth + 1);
        },
        .optional => |o| {
            hashType(h, o.child, depth + 1);
        },
        .@"struct" => |s| {
            fnvMixBytes(h, @tagName(s.layout));
            fnvMixInt(h, @intFromBool(s.is_tuple));
            fnvMixInt(h, s.field_names.len);
            inline for (s.field_names, s.field_types, s.field_attrs) |fname, ftype, fattr| {
                fnvMixBytes(h, fname);
                fnvMixInt(h, @intFromBool(fattr.@"comptime"));
                if (!fattr.@"comptime") {
                    if (s.layout != .@"packed") {
                        fnvMixInt(h, @offsetOf(T, fname));
                    } else {
                        fnvMixInt(h, @bitOffsetOf(T, fname));
                    }
                    fnvMixInt(h, fattr.@"align" orelse @alignOf(ftype));
                }
                hashType(h, ftype, depth + 1);
            }
        },
        .@"union" => |u| {
            fnvMixBytes(h, @tagName(u.layout));
            fnvMixInt(h, @intFromBool(u.tag_type != null));
            if (u.tag_type) |Tag| hashType(h, Tag, depth + 1);
            fnvMixInt(h, u.field_names.len);
            inline for (u.field_names, u.field_types, u.field_attrs) |fname, ftype, fattr| {
                fnvMixBytes(h, fname);
                fnvMixInt(h, fattr.@"align" orelse @alignOf(ftype));
                hashType(h, ftype, depth + 1);
            }
        },
        .@"enum" => |e| {
            hashType(h, e.tag_type, depth + 1);
            fnvMixBytes(h, @tagName(e.mode));
            fnvMixInt(h, e.field_names.len);
            inline for (e.field_names, e.field_values) |fname, fval| {
                fnvMixBytes(h, fname);
                fnvMixInt(h, if (fval >= 0) @as(u64, @intCast(fval)) else @as(u64, @bitCast(@as(i64, @intCast(fval)))));
            }
        },
        .error_union => |eu| {
            hashType(h, eu.payload, depth + 1);
            hashType(h, eu.error_set, depth + 1);
        },
        .error_set => |es| {
            if (es.error_names) |list| {
                // Hash error names order-independently so `@typeInfo` CU-specific
                // ordering never causes cross-unit layout-hash skew.
                fnvMixInt(h, list.len);
                var acc_xor: u64 = 0;
                var acc_sum: u64 = 0;
                inline for (list) |ename| {
                    var eh: u64 = 0xcbf29ce484222325;
                    fnvMixBytes(&eh, ename);
                    acc_xor ^= eh;
                    acc_sum +%= eh;
                }
                fnvMixInt(h, acc_xor);
                fnvMixInt(h, acc_sum);
            } else {
                fnvMixBytes(h, "anyerror");
            }
        },
        .@"fn" => |f| {
            fnvMixBytes(h, @tagName(f.attrs.@"callconv"));
            fnvMixInt(h, f.param_types.len);
            inline for (f.param_types) |pt_opt| {
                if (pt_opt) |pt| fnvMixTypeName(h, @typeName(pt));
            }
            if (f.return_type) |rt| fnvMixTypeName(h, @typeName(rt));
        },
        .@"opaque", .frame, .@"anyframe", .spirv => {
            fnvMixTypeName(h, @typeName(T));
        },
    }
}

fn validateCellName(comptime name: []const u8) void {
    if (name.len == 0) @compileError("Shared cell name must not be empty");
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
        if (!ok) @compileError("Shared cell name must contain only ASCII [a-zA-Z0-9_]: " ++ name);
    }
}

fn hex16(comptime val: u64) [16]u8 {
    const alphabet = "0123456789abcdef";
    var out: [16]u8 = undefined;
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        const shift: u6 = @intCast((15 - i) * 4);
        out[i] = alphabet[@as(usize, @intCast((val >> shift) & 0xf))];
    }
    return out;
}

/// Process-wide shared mutable cell.
///
/// The owner unit (`!in_unit`) holds `storage` and exports a C-ABI address getter whose symbol
/// includes `layoutHash(T)`. Consumer units (`in_unit`) resolve the pointer once via `@extern`
/// and cache it atomically.
pub fn Shared(comptime T: type, comptime name: []const u8, comptime init_value: T) type {
    return SharedImpl(T, name, init_value, in_unit);
}

/// Process-wide shared `threadlocal` cell.
///
/// The owner unit (`!in_unit`) holds `threadlocal var storage` and exports a C-ABI address getter.
/// Consumer units (`in_unit`) call the exported getter on every access so each thread receives
/// its own TLS slot from the owner unit (never cached across threads).
pub fn SharedThreadLocal(comptime T: type, comptime name: []const u8, comptime init_value: T) type {
    return SharedThreadLocalImpl(T, name, init_value, in_unit);
}

/// Pure unit-ownership decision factored for direct unit testing across all root configurations.
/// When `!units_enabled` (monolithic `-Dunits=false` or tests), every cell is locally owned (`true`,
/// zero `@extern` overhead). Under `-Dunits=true`, an omitted `sushi_unit` (`null`) denotes `.host`,
/// a legacy `bool` `sushi_unit` owns cells iff `!u`, and an enum tag owns cells iff `u == owner_tag`.
pub fn isUnitOwnerFor(comptime units_enabled: bool, comptime unit_opt: anytype, comptime owner_tag: anytype) bool {
    if (!units_enabled) return true;
    const T = @TypeOf(unit_opt);
    if (T == @TypeOf(null)) return owner_tag == .host;
    if (T == bool) return !unit_opt and owner_tag == .host;
    return unit_opt == owner_tag;
}

/// True when the active compile unit owns cells assigned to `owner_tag`.
/// Gated on `unitsEnabled()` so `-Dunits=false` and monolithic tests own every cell locally with
/// zero `@extern`, while `-Dunits=true` test roots delegate ownership to `root.unit_split.isLocal`.
pub fn isUnitOwner(comptime owner_tag: anytype) bool {
    if (!unitsEnabled()) return true;
    const root = @import("root");
    if (@hasDecl(root, "sushi_test_units")) {
        return @import("module_root").unit_split.isLocal(owner_tag);
    }
    if (@hasDecl(root, "unit_split") and @hasDecl(root.unit_split, "isLocal")) {
        return root.unit_split.isLocal(owner_tag);
    }
    if (!@hasDecl(root, "sushi_unit")) return isUnitOwnerFor(true, null, owner_tag);
    return isUnitOwnerFor(true, root.sushi_unit, owner_tag);
}

/// Process-wide shared mutable cell owned by a specific non-host compile unit (e.g. `.dsv41`).
/// Monolithic/test builds and the named owner unit hold `storage` directly; other compile units
/// resolve `&storage` via `@extern`.
pub fn SharedOwned(comptime owner_tag: anytype, comptime T: type, comptime name: []const u8, comptime init_value: T) type {
    return SharedImpl(T, name, init_value, !isUnitOwner(owner_tag));
}

/// Process-wide shared `threadlocal` cell owned by a specific non-host compile unit.
pub fn SharedThreadLocalOwned(comptime owner_tag: anytype, comptime T: type, comptime name: []const u8, comptime init_value: T) type {
    return SharedThreadLocalImpl(T, name, init_value, !isUnitOwner(owner_tag));
}

/// Internal parameterized implementation allowing tests to exercise both owner and consumer paths.
fn SharedImpl(comptime T: type, comptime name: []const u8, comptime init_value: T, comptime consumer_mode: bool) type {
    comptime {
        validateCellName(name);
        if (@sizeOf(T) == 0) @compileError("Shared(T) requires a non-zero-sized type");
    }
    return struct {
        pub const Value = T;
        pub const cell_name: []const u8 = name;
        pub const layout_hash: u64 = layoutHash(T);
        pub const is_shared_cell: bool = true;
        pub const is_thread_local: bool = false;
        const hash_hex = hex16(layout_hash);
        pub const symbol_name: [:0]const u8 = "sushi_shared_" ++ name ++ "_" ++ hash_hex;

        var storage: T = init_value;
        var cached: std.atomic.Value(?*T) = .init(null);

        fn addr() callconv(.c) *anyopaque {
            return @ptrCast(&storage);
        }

        comptime {
            if (!consumer_mode) {
                @export(&addr, .{ .name = symbol_name, .visibility = .hidden });
            }
        }

        /// Returns a pointer to the single process-wide `T` instance.
        pub inline fn get() *T {
            @setEvalBranchQuota(100_000);
            if (!consumer_mode) return &storage;
            if (cached.load(.monotonic)) |p| return p;
            const getter = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = symbol_name });
            const p: *T = @ptrCast(@alignCast(getter()));
            cached.store(p, .monotonic);
            return p;
        }

        /// Force-retains the exported symbol and backing storage in the owner unit so
        /// `ReleaseFast` / dead-stripping never drops cells used only by consumer `.o` units.
        pub inline fn keep() void {
            if (!consumer_mode) {
                std.mem.doNotOptimizeAway(&addr);
                std.mem.doNotOptimizeAway(&storage);
            }
        }
    };
}

fn SharedThreadLocalImpl(comptime T: type, comptime name: []const u8, comptime init_value: T, comptime consumer_mode: bool) type {
    comptime {
        validateCellName(name);
        if (@sizeOf(T) == 0) @compileError("SharedThreadLocal(T) requires a non-zero-sized type");
    }
    return struct {
        pub const Value = T;
        pub const cell_name: []const u8 = name;
        pub const layout_hash: u64 = layoutHash(T);
        pub const is_shared_cell: bool = true;
        pub const is_thread_local: bool = true;
        const hash_hex = hex16(layout_hash);
        pub const symbol_name: [:0]const u8 = "sushi_shared_tls_" ++ name ++ "_" ++ hash_hex;

        threadlocal var storage: T = init_value;

        fn addr() callconv(.c) *anyopaque {
            return @ptrCast(&storage);
        }

        comptime {
            if (!consumer_mode) {
                @export(&addr, .{ .name = symbol_name, .visibility = .hidden });
            }
        }

        /// Returns a pointer to the current thread's `T` slot owned by the process owner unit.
        pub inline fn get() *T {
            if (!consumer_mode) return &storage;
            const getter = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = symbol_name });
            return @ptrCast(@alignCast(getter()));
        }

        /// Force-retains the exported TLS accessor in the owner unit against dead-stripping.
        pub inline fn keep() void {
            if (!consumer_mode) {
                std.mem.doNotOptimizeAway(&addr);
            }
        }
    };
}

/// Comptime-validates a registry tuple of `Shared` / `SharedThreadLocal` cell types:
/// every element must be a shared cell and no two cells may share the same `cell_name`.
pub fn validateRegistry(comptime cells: anytype) void {
    comptime {
        @setEvalBranchQuota(200_000);
        for (0..cells.len) |i| {
            const Cell = cells[i];
            if (!@hasDecl(Cell, "is_shared_cell") or !Cell.is_shared_cell) {
                @compileError("shared_cell registry entry is not a Shared/SharedThreadLocal cell");
            }
            for (0..i) |j| {
                const Prev = cells[j];
                if (std.mem.eql(u8, Prev.cell_name, Cell.cell_name)) {
                    @compileError("duplicate shared_cell registry name: " ++ Cell.cell_name);
                }
            }
        }
    }
}

/// Validates and force-retains every cell in `cells` (a tuple of `Shared` / `SharedThreadLocal`
/// types). Call from the owner unit's startup/root so every exported symbol survives `ReleaseFast`.
pub fn keepAll(comptime cells: anytype) void {
    comptime validateRegistry(cells);
    inline for (cells) |Cell| {
        Cell.keep();
    }
}

test "shared_cell: layoutHash distinguishes size, alignment, field names, and field order" {
    const A = struct { x: u32, y: u64 };
    const B = struct { x: u32, y: u64 };
    const Reordered = struct { y: u64, x: u32 };
    const Renamed = struct { a: u32, y: u64 };
    const Wider = struct { x: u64, y: u64 };
    const Signed = struct { x: i32, y: u64 };
    const SelfRef = struct {
        const Self = @This();
        next: ?*Self = null,
        val: u64 = 0,
    };

    try std.testing.expectEqual(layoutHash(u32), layoutHash(u32));
    try std.testing.expectEqual(layoutHash(A), layoutHash(B));
    try std.testing.expect(layoutHash(A) != layoutHash(Reordered));
    try std.testing.expect(layoutHash(A) != layoutHash(Renamed));
    try std.testing.expect(layoutHash(A) != layoutHash(Wider));
    try std.testing.expect(layoutHash(A) != layoutHash(Signed));
    try std.testing.expect(layoutHash(u32) != layoutHash(i32));
    try std.testing.expect(layoutHash(u32) != layoutHash(u64));
    // Self-referential pointer structs hash without infinite comptime recursion.
    try std.testing.expect(layoutHash(SelfRef) != 0);
}

test "shared_cell: Shared holds process-wide state and consumer resolves owner export" {
    const Owner = SharedImpl(u64, "test_shared_roundtrip", 41, false);
    const Consumer = SharedImpl(u64, "test_shared_roundtrip", 0, true);
    Owner.keep();
    try std.testing.expectEqualStrings(Owner.symbol_name, Consumer.symbol_name);
    try std.testing.expect(std.mem.startsWith(u8, Owner.symbol_name, "sushi_shared_test_shared_roundtrip_"));

    try std.testing.expectEqual(@as(u64, 41), Owner.get().*);
    Consumer.get().* += 1;
    try std.testing.expectEqual(@as(u64, 42), Owner.get().*);
    try std.testing.expectEqual(Owner.get(), Consumer.get());
}

test "shared_cell: SharedThreadLocal isolates per-thread slots across owner and consumer" {
    const Owner = SharedThreadLocalImpl(u32, "test_shared_tls_roundtrip", 7, false);
    const Consumer = SharedThreadLocalImpl(u32, "test_shared_tls_roundtrip", 0, true);
    Owner.keep();
    try std.testing.expectEqualStrings(Owner.symbol_name, Consumer.symbol_name);

    Owner.get().* = 19;
    try std.testing.expectEqual(@as(u32, 19), Consumer.get().*);

    var worker_seen: [2]u32 = .{ 0, 0 };
    const t = try std.Thread.spawn(.{}, struct {
        fn run(out: *[2]u32) void {
            out[0] = Consumer.get().*;
            Consumer.get().* = 99;
            out[1] = Owner.get().*;
        }
    }.run, .{&worker_seen});
    t.join();

    try std.testing.expectEqual(@as(u32, 7), worker_seen[0]);
    try std.testing.expectEqual(@as(u32, 99), worker_seen[1]);
    try std.testing.expectEqual(@as(u32, 19), Owner.get().*);
}

test "shared_cell: keepAll validates unique registry cells" {
    const C1 = Shared(u32, "test_reg_alpha", 1);
    const C2 = SharedThreadLocal(u32, "test_reg_beta", 2);
    keepAll(.{ C1, C2 });
    try std.testing.expectEqual(@as(u32, 1), C1.get().*);
    try std.testing.expectEqual(@as(u32, 2), C2.get().*);
}

test "shared_cell: typeIdentityHash distinguishes same-size structs with different field types" {
    const AsU32 = struct { x: u32, y: u32 };
    const AsF32 = struct { x: f32, y: f32 };
    try std.testing.expectEqual(@sizeOf(AsU32), @sizeOf(AsF32));
    try std.testing.expect(typeIdentityHash(AsU32) != typeIdentityHash(AsF32));

    var h1: u64 = 0xcbf29ce484222325;
    var h2: u64 = 0xcbf29ce484222325;
    var h3: u64 = 0xcbf29ce484222325;
    fnvMixTypeName(&h1, "tensor.Array");
    fnvMixTypeName(&h2, "tensor_host.tensor.Array");
    fnvMixTypeName(&h3, "root.tensor.Array");
    try std.testing.expectEqual(h1, h2);
    try std.testing.expectEqual(h1, h3);

    var g1: u64 = 0xcbf29ce484222325;
    var g2: u64 = 0xcbf29ce484222325;
    fnvMixTypeName(&g1, "foo.Bar(tensor_host.tensor.Array)");
    fnvMixTypeName(&g2, "foo.Bar(tensor.Array)");
    try std.testing.expectEqual(g1, g2);

    var n1: u64 = 0xcbf29ce484222325;
    var n2: u64 = 0xcbf29ce484222325;
    fnvMixTypeName(&n1, "my_tensor_host.Foo");
    fnvMixTypeName(&n2, "my_Foo");
    try std.testing.expect(n1 != n2);
}

test "shared_cell: isUnitOwner gates on unitsEnabled and isolates decentralized unit owners" {
    // Live unit ownership matches `unitsEnabled()` / `root.unit_split.isLocal`.
    if (comptime !unitsEnabled()) {
        try std.testing.expect(isUnitOwner(.shared_cells));
        try std.testing.expect(isUnitOwner(.host));
        try std.testing.expect(isUnitOwner(.cooler));
        try std.testing.expect(isUnitOwner(.scheduler));
        try std.testing.expect(isUnitOwner(.media));
    } else {
        try std.testing.expect(!isUnitOwner(.shared_cells));
        try std.testing.expect(isUnitOwner(.host));
    }

    try std.testing.expect(isUnitOwnerFor(false, .cooler, .shared_cells));
    try std.testing.expect(isUnitOwnerFor(false, .link, .host));
    try std.testing.expect(isUnitOwnerFor(false, null, .cooler));

    // Under `-Dunits=true`, each unit owns ONLY its own tag; omitted `sushi_unit` (`null`) is `.host`.
    try std.testing.expect(isUnitOwnerFor(true, null, .host));
    try std.testing.expect(!isUnitOwnerFor(true, null, .shared_cells));
    try std.testing.expect(!isUnitOwnerFor(true, null, .cooler));
    try std.testing.expect(!isUnitOwnerFor(true, null, .scheduler));

    try std.testing.expect(isUnitOwnerFor(true, .shared_cells, .shared_cells));
    try std.testing.expect(!isUnitOwnerFor(true, .shared_cells, .host));
    try std.testing.expect(!isUnitOwnerFor(true, .shared_cells, .cooler));

    try std.testing.expect(isUnitOwnerFor(true, .cooler, .cooler));
    try std.testing.expect(!isUnitOwnerFor(true, .cooler, .shared_cells));
    try std.testing.expect(!isUnitOwnerFor(true, .link, .host));
    try std.testing.expectEqual(isUnitOwnerFor(true, .link, .shared_cells), false);
}

test "shared_cell: layoutHash hashes error sets order-independently" {
    const E1 = error{ Alpha, Beta, Gamma };
    const E2 = error{ Gamma, Alpha, Beta };
    const E3 = error{ Alpha, Beta, Delta };
    try std.testing.expectEqual(layoutHash(E1), layoutHash(E2));
    try std.testing.expect(layoutHash(E1) != layoutHash(E3));
}
