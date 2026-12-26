//! Pure, arch-agnostic opaque handle types shared across `model.zig`, `trunk.zig`,
//! `model_handle.zig`, `prefix_cache.zig`, `arch/sched_types.zig`, and `arch/vtable.zig`.
//!
//! Imports ONLY `std`, `meta.zig`, and `opaque_box.zig` — NEVER `registry.zig`,
//! `scheduler.zig`, `mlx.zig`, or any concrete `src/<arch>/` module.
const std = @import("std");
const meta = @import("meta.zig");
const opaque_box = @import("opaque_box.zig");

pub const Tag = meta.Tag;
pub const OpaqueBox = opaque_box.OpaqueBox;

/// Type-erased handle to `arch/media.Tower` across trait and vtable boundaries.
pub const MediaTowerOpaque = opaque {};

/// Type-erased handle to `trunk.Trunk` across vtable and unit boundaries.
pub const TrunkOpaque = opaque {};

/// Type-erased handle to a per-slot arch request (`SlotRequest` / `CtxBox.request_ptr`).
pub const SlotRequestOpaque = opaque {};

/// Type-erased handle to an arch's live prefix-cache restore target (`PrefixState`).
pub const PrefixStateOpaque = opaque {};

/// Fixed-capacity inline value storage for an architecture's `OwnConfig` inside `ModelConfig`.
/// Value-copyable with zero heap allocation and compile-time size/alignment verification.
pub const OwnConfigBox = OpaqueBox(8192, 16);

/// Fixed-capacity inline value storage for `Trunk.arch_state`.
/// Preserves stack-allocated `var xfm: Trunk = ...` test compatibility with zero heap allocation.
pub const StateBox = struct {
    tag: ?Tag = null,
    box: OpaqueBox(20480, 16) = .{},

    pub fn get(self: *const StateBox, comptime T: type) ?*const T {
        return self.box.get(T);
    }

    pub fn getMut(self: *StateBox, comptime T: type) ?*T {
        return self.box.getMut(T);
    }

    pub fn ensure(self: *StateBox, comptime tag: Tag, comptime T: type) *T {
        if (!self.box.isSet()) {
            self.tag = tag;
        } else if (self.tag) |cur| {
            if (cur != tag) @panic("StateBox.ensure: arch tag mismatch");
        }
        return self.box.ensure(T);
    }

    pub fn set(self: *StateBox, comptime tag: Tag, val: anytype) void {
        self.tag = tag;
        self.box.set(val);
    }

    pub fn clear(self: *StateBox) void {
        self.tag = null;
        self.box.clear();
    }
};

/// Fixed-capacity inline value storage for `ForwardCtx.arch_ctx`.
/// Value-copied on every `defaultCtx()` / forward call with zero heap allocation.
pub const CtxBox = struct {
    tag: ?Tag = null,
    /// Optional typed opaque pointer to a slot's active arch `Request` (when the arch keeps per-slot requests).
    request_ptr: ?*SlotRequestOpaque = null,
    box: OpaqueBox(512, 16) = .{},

    pub fn get(self: *const CtxBox, comptime T: type) ?*const T {
        return self.box.get(T);
    }

    pub fn getMut(self: *CtxBox, comptime T: type) ?*T {
        return self.box.getMut(T);
    }

    pub fn ensure(self: *CtxBox, comptime tag: Tag, comptime T: type) *T {
        if (!self.box.isSet()) {
            self.tag = tag;
        } else if (self.tag) |cur| {
            if (cur != tag) @panic("CtxBox.ensure: arch tag mismatch");
        }
        return self.box.ensure(T);
    }

    pub fn set(self: *CtxBox, comptime tag: Tag, val: anytype) void {
        if (self.tag != tag) self.request_ptr = null;
        self.tag = tag;
        self.box.set(val);
    }

    pub fn clear(self: *CtxBox) void {
        self.tag = null;
        self.request_ptr = null;
        self.box.clear();
    }
};

/// Fixed-capacity inline value storage for one architecture's `memory_bill.OptionState`.
pub const OptionStateBox = OpaqueBox(64, 8);

/// Fixed-capacity inline value storage for `VerifyQsaSaved` in `arch/prefix.zig`.
pub const VerifyQsaSavedBox = OpaqueBox(256, 8);

/// Type-erased borrowed reference to a slot's arch-owned request (`RequestRef`).
pub const RequestRef = struct {
    tag: Tag,
    ptr: *anyopaque,
    position_fn: *const fn (*const anyopaque) callconv(.c) usize,

    pub fn arch(self: RequestRef) Tag {
        return self.tag;
    }

    pub fn position(self: RequestRef) usize {
        return self.position_fn(self.ptr);
    }

    pub fn as(self: RequestRef, comptime T: type) *T {
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn asChecked(self: RequestRef, comptime expected: Tag, comptime T: type) *T {
        if (self.tag != expected) @panic("RequestRef.asChecked: arch tag mismatch");
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn asCheckedConst(self: RequestRef, comptime expected: Tag, comptime T: type) *const T {
        if (self.tag != expected) @panic("RequestRef.asCheckedConst: arch tag mismatch");
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn tryAs(self: RequestRef, comptime expected: Tag, comptime T: type) ?*T {
        if (self.tag != expected) return null;
        return @ptrCast(@alignCast(self.ptr));
    }
};

/// Type-erased heap-owned per-slot request state (`Slot.request`).
pub const SlotRequest = struct {
    tag: Tag,
    ptr: *SlotRequestOpaque,
    allocator: std.mem.Allocator,
    deinit_fn: *const fn (*anyopaque, *const std.mem.Allocator) callconv(.c) void,
    reset_fn: *const fn (*anyopaque) callconv(.c) void,
    resident_bytes_fn: *const fn (*const anyopaque) callconv(.c) u64,
    position_fn: *const fn (*const anyopaque) callconv(.c) usize,

    pub fn create(comptime tag: Tag, allocator: std.mem.Allocator, value: anytype) !SlotRequest {
        const T = @TypeOf(value);
        const p = try allocator.create(T);
        p.* = value;
        const Ops = struct {
            fn deinitImpl(raw: *anyopaque, a: *const std.mem.Allocator) callconv(.c) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.deinit();
                a.destroy(typed);
            }
            fn resetImpl(raw: *anyopaque) callconv(.c) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.reset();
            }
            fn residentBytesImpl(raw: *const anyopaque) callconv(.c) u64 {
                const typed: *const T = @ptrCast(@alignCast(raw));
                return typed.residentBytes();
            }
            fn positionImpl(raw: *const anyopaque) callconv(.c) usize {
                const typed: *const T = @ptrCast(@alignCast(raw));
                return if (comptime @hasDecl(T, "position")) typed.position() else typed.offset;
            }
        };
        return .{
            .tag = tag,
            .ptr = @ptrCast(p),
            .allocator = allocator,
            .deinit_fn = &Ops.deinitImpl,
            .reset_fn = &Ops.resetImpl,
            .resident_bytes_fn = &Ops.residentBytesImpl,
            .position_fn = &Ops.positionImpl,
        };
    }

    /// Host-only (`vtable_builder.buildHost`) constructor: omits GPU forward teardown
    /// (`typed.deinit()` / `typed.reset()`) so CPU-only host test binaries that do not link
    /// `*_forward.o` can exercise `init_request` without unresolved `sushi_<arch>_forward_*` externs.
    pub fn createHost(comptime tag: Tag, allocator: std.mem.Allocator, value: anytype) !SlotRequest {
        comptime if (!@import("builtin").is_test) @compileError("SlotRequest.createHost is host-test-only");
        const T = @TypeOf(value);
        const p = try allocator.create(T);
        p.* = value;
        const Ops = struct {
            fn deinitImpl(raw: *anyopaque, a: *const std.mem.Allocator) callconv(.c) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                a.destroy(typed);
            }
            fn resetImpl(_: *anyopaque) callconv(.c) void {}
            fn residentBytesImpl(raw: *const anyopaque) callconv(.c) u64 {
                const typed: *const T = @ptrCast(@alignCast(raw));
                return typed.residentBytes();
            }
            fn positionImpl(raw: *const anyopaque) callconv(.c) usize {
                const typed: *const T = @ptrCast(@alignCast(raw));
                return if (comptime @hasDecl(T, "position")) typed.position() else typed.offset;
            }
        };
        return .{
            .tag = tag,
            .ptr = @ptrCast(p),
            .allocator = allocator,
            .deinit_fn = &Ops.deinitImpl,
            .reset_fn = &Ops.resetImpl,
            .resident_bytes_fn = &Ops.residentBytesImpl,
            .position_fn = &Ops.positionImpl,
        };
    }

    pub fn as(self: *SlotRequest, comptime tag: Tag, comptime T: type) ?*T {
        if (self.tag != tag) return null;
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn asConst(self: *const SlotRequest, comptime tag: Tag, comptime T: type) ?*const T {
        if (self.tag != tag) return null;
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn ref(self: *SlotRequest) RequestRef {
        return .{
            .tag = self.tag,
            .ptr = @ptrCast(self.ptr),
            .position_fn = self.position_fn,
        };
    }

    pub fn deinit(self: *SlotRequest) void {
        self.deinit_fn(@ptrCast(self.ptr), &self.allocator);
    }

    pub fn reset(self: *SlotRequest) void {
        self.reset_fn(@ptrCast(self.ptr));
    }

    pub fn residentBytes(self: *const SlotRequest) u64 {
        return self.resident_bytes_fn(@ptrCast(self.ptr));
    }
};

/// Type-erased live prefix-cache restore target (`arch/prefix.State`).
/// Every arch with prefix state already stores a pointer (e.g. `*Model`).
pub const PrefixState = struct {
    tag: Tag,
    ptr: *PrefixStateOpaque,

    pub fn of(comptime tag: Tag, ptr: anytype) PrefixState {
        return .{ .tag = tag, .ptr = @ptrCast(ptr) };
    }

    pub fn as(self: PrefixState, comptime T: type) T {
        return @ptrCast(@alignCast(self.ptr));
    }

    pub fn asChecked(self: PrefixState, comptime expected: Tag, comptime T: type) T {
        if (self.tag != expected) @panic("PrefixState.asChecked: arch tag mismatch");
        return @ptrCast(@alignCast(self.ptr));
    }
};

comptime {
    const BaselineStateBox = struct {
        tag: ?Tag = null,
        box: OpaqueBox(20480, 16) = .{},
    };
    const BaselineCtxBox = struct {
        tag: ?Tag = null,
        request_ptr: ?*anyopaque = null,
        box: OpaqueBox(512, 16) = .{},
    };
    if (@sizeOf(StateBox) != @sizeOf(BaselineStateBox)) {
        @compileError("StateBox must not grow beyond its OpaqueBox(20480, 16) baseline");
    }
    if (@sizeOf(CtxBox) != @sizeOf(BaselineCtxBox)) {
        @compileError("CtxBox must not grow beyond its OpaqueBox(512, 16) baseline");
    }
}

/// Type-erased per-`HotPrefixCache` arch state (`arch/prefix.CacheState`).
/// Lazily heap-allocated on first access by the owning arch and freed in `deinitCacheState`.
pub const PrefixCacheState = struct {
    tag: ?Tag = null,
    ptr: ?*anyopaque = null,
    type_hash: u64 = 0,
    deinit_fn: ?*const fn (*anyopaque, *const std.mem.Allocator) callconv(.c) void = null,

    pub fn get(self: *const PrefixCacheState, comptime tag: Tag, comptime T: type) ?*const T {
        const expected = comptime opaque_box.typeIdentityHash(T);
        if (self.tag != tag or self.type_hash != expected) return null;
        const p = self.ptr orelse return null;
        return @ptrCast(@alignCast(p));
    }

    pub fn getMut(self: *PrefixCacheState, comptime tag: Tag, comptime T: type) ?*T {
        const expected = comptime opaque_box.typeIdentityHash(T);
        if (self.tag != tag or self.type_hash != expected) return null;
        const p = self.ptr orelse return null;
        return @ptrCast(@alignCast(p));
    }

    /// Lazily allocates and default-initializes `T` on the heap if empty.
    /// If already initialized for a different architecture tag or concrete type, tears down the previous state first.
    pub fn ensure(self: *PrefixCacheState, comptime tag: Tag, comptime T: type, allocator: std.mem.Allocator) !*T {
        if (self.getMut(tag, T)) |p| return p;
        const p = try allocator.create(T);
        p.* = .{};
        if (self.ptr != null) self.deinit(allocator);
        const Ops = struct {
            fn destroy(raw: *anyopaque, a: *const std.mem.Allocator) callconv(.c) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.deinit(a.*);
                a.destroy(typed);
            }
        };
        self.tag = tag;
        self.ptr = p;
        self.type_hash = comptime opaque_box.typeIdentityHash(T);
        self.deinit_fn = &Ops.destroy;
        return p;
    }

    pub fn deinit(self: *PrefixCacheState, allocator: std.mem.Allocator) void {
        if (self.ptr) |p| {
            if (self.deinit_fn) |f| f(p, &allocator);
        }
        self.* = .{};
    }
};

/// Type-erased speculative draft-head cache (`arch/drafter.DraftCache`).
pub const DraftCacheHandle = struct {
    tag: Tag,
    box: OpaqueBox(128, 16) = .{},

    pub fn of(comptime tag: Tag, val: anytype) DraftCacheHandle {
        return .{ .tag = tag, .box = OpaqueBox(128, 16).init(val) };
    }

    pub fn as(self: *const DraftCacheHandle, comptime T: type) *const T {
        return self.box.get(T).?;
    }

    pub fn asMut(self: *DraftCacheHandle, comptime T: type) *T {
        return self.box.getMut(T).?;
    }
};

/// Type-erased resident vision tower (`arch/media.Tower`).
pub const MediaTowerHandle = struct {
    tag: Tag,
    ptr: *anyopaque,
    allocator: std.mem.Allocator,
};

test "PrefixCacheState.ensure cleans up previous tag allocation without leaking" {
    const tags = comptime std.meta.tags(Tag);
    if (comptime tags.len < 2) return;
    const tag_a = tags[0];
    const tag_b = tags[1];

    const Tracked = struct {
        buf: ?[]u8 = null,
        deinit_hits: ?*usize = null,

        pub fn deinit(self: *@This(), a: std.mem.Allocator) void {
            if (self.buf) |b| a.free(b);
            if (self.deinit_hits) |h| h.* += 1;
            self.buf = null;
        }
    };

    const alloc = std.testing.allocator;
    var state: PrefixCacheState = .{};
    defer state.deinit(alloc);

    var a_deinits: usize = 0;
    const a = try state.ensure(tag_a, Tracked, alloc);
    a.buf = try alloc.alloc(u8, 64);
    a.deinit_hits = &a_deinits;

    // Switching tags must tear down and free tag_a's heap allocation before overwriting.
    var b_deinits: usize = 0;
    const b = try state.ensure(tag_b, Tracked, alloc);
    b.buf = try alloc.alloc(u8, 32);
    b.deinit_hits = &b_deinits;

    try std.testing.expectEqual(@as(usize, 1), a_deinits);
    try std.testing.expectEqual(@as(?Tag, tag_b), state.tag);
    try std.testing.expect(state.get(tag_a, Tracked) == null);
    try std.testing.expect(state.get(tag_b, Tracked) != null);
}

test "PrefixCacheState guards against same-tag type confusion and CtxBox.set clears stale request_ptr on tag switch" {
    const tags = comptime std.meta.tags(Tag);
    const tag_a = tags[0];

    const TypeA = struct {
        val: u64 = 11,
        deinits: ?*usize = null,
        pub fn deinit(self: *@This(), _: std.mem.Allocator) void {
            if (self.deinits) |d| d.* += 1;
        }
    };
    const TypeB = struct {
        other: i32 = -7,
        pub fn deinit(_: *@This(), _: std.mem.Allocator) void {}
    };

    const alloc = std.testing.allocator;
    var state: PrefixCacheState = .{};
    defer state.deinit(alloc);

    var a_deinits: usize = 0;
    const a = try state.ensure(tag_a, TypeA, alloc);
    a.deinits = &a_deinits;

    // Reading the same tag with a different concrete type must return null (no UB cast).
    try std.testing.expect(state.get(tag_a, TypeB) == null);
    try std.testing.expect(state.getMut(tag_a, TypeB) == null);

    // Calling ensure with a different type under the same tag must tear down TypeA first.
    const b = try state.ensure(tag_a, TypeB, alloc);
    try std.testing.expectEqual(@as(usize, 1), a_deinits);
    try std.testing.expectEqual(@as(i32, -7), b.other);
    try std.testing.expect(state.get(tag_a, TypeA) == null);

    if (comptime tags.len >= 2) {
        const tag_b = tags[1];
        var dummy_req: u64 = 0x1234;
        var ctx_box: CtxBox = .{ .tag = tag_a, .request_ptr = @ptrCast(&dummy_req) };
        ctx_box.set(tag_a, TypeA{});
        try std.testing.expect(ctx_box.request_ptr != null);
        ctx_box.set(tag_b, TypeB{});
        try std.testing.expectEqual(@as(?*SlotRequestOpaque, null), ctx_box.request_ptr);
    }
}

test "RequestRef.asChecked/tryAs and PrefixState.asChecked enforce arch tag discipline with zero box growth" {
    const tags = comptime std.meta.tags(Tag);
    const tag_a = tags[0];

    const DummyReq = struct {
        offset: usize = 42,
        pub fn deinit(_: *@This()) void {}
        pub fn reset(_: *@This()) void {}
        pub fn residentBytes(_: *const @This()) u64 {
            return 0;
        }
    };

    var sr = try SlotRequest.create(tag_a, std.testing.allocator, DummyReq{});
    defer sr.deinit();

    const rref = sr.ref();
    try std.testing.expectEqual(@as(usize, 42), rref.asChecked(tag_a, DummyReq).offset);
    try std.testing.expectEqual(@as(usize, 42), rref.asCheckedConst(tag_a, DummyReq).offset);
    try std.testing.expect(rref.tryAs(tag_a, DummyReq) != null);

    var state_target: u64 = 0xfeedface;
    const ps = PrefixState.of(tag_a, &state_target);
    try std.testing.expectEqual(@as(u64, 0xfeedface), ps.asChecked(tag_a, *u64).*);

    var ctx: CtxBox = .{ .tag = tag_a, .request_ptr = sr.ptr };
    try std.testing.expectEqual(@as(?*SlotRequestOpaque, sr.ptr), ctx.request_ptr);

    if (comptime tags.len >= 2) {
        const tag_b = tags[1];
        try std.testing.expectEqual(@as(?*DummyReq, null), rref.tryAs(tag_b, DummyReq));
        try std.testing.expectEqual(@as(?*DummyReq, null), sr.as(tag_b, DummyReq));
        ctx.set(tag_b, DummyReq{});
        try std.testing.expectEqual(@as(?*SlotRequestOpaque, null), ctx.request_ptr);
    }
}
