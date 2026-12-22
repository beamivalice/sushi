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
        if (!self.box.isSet()) self.tag = tag;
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
    /// Optional raw pointer to a slot's active arch `Request` (when the arch keeps per-slot requests).
    request_ptr: ?*anyopaque = null,
    box: OpaqueBox(512, 16) = .{},

    pub fn get(self: *const CtxBox, comptime T: type) ?*const T {
        return self.box.get(T);
    }

    pub fn getMut(self: *CtxBox, comptime T: type) ?*T {
        return self.box.getMut(T);
    }

    pub fn ensure(self: *CtxBox, comptime tag: Tag, comptime T: type) *T {
        if (!self.box.isSet()) self.tag = tag;
        return self.box.ensure(T);
    }

    pub fn set(self: *CtxBox, comptime tag: Tag, val: anytype) void {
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
    position_fn: *const fn (*const anyopaque) usize,

    pub fn arch(self: RequestRef) Tag {
        return self.tag;
    }

    pub fn position(self: RequestRef) usize {
        return self.position_fn(self.ptr);
    }

    pub fn as(self: RequestRef, comptime T: type) *T {
        return @ptrCast(@alignCast(self.ptr));
    }
};

/// Type-erased heap-owned per-slot request state (`Slot.request`).
pub const SlotRequest = struct {
    tag: Tag,
    ptr: *anyopaque,
    allocator: std.mem.Allocator,
    deinit_fn: *const fn (*anyopaque, std.mem.Allocator) void,
    reset_fn: *const fn (*anyopaque) void,
    resident_bytes_fn: *const fn (*const anyopaque) u64,
    position_fn: *const fn (*const anyopaque) usize,

    pub fn create(comptime tag: Tag, allocator: std.mem.Allocator, value: anytype) !SlotRequest {
        const T = @TypeOf(value);
        const p = try allocator.create(T);
        p.* = value;
        const Ops = struct {
            fn deinitImpl(raw: *anyopaque, a: std.mem.Allocator) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.deinit();
                a.destroy(typed);
            }
            fn resetImpl(raw: *anyopaque) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.reset();
            }
            fn residentBytesImpl(raw: *const anyopaque) u64 {
                const typed: *const T = @ptrCast(@alignCast(raw));
                return typed.residentBytes();
            }
            fn positionImpl(raw: *const anyopaque) usize {
                const typed: *const T = @ptrCast(@alignCast(raw));
                return if (comptime @hasDecl(T, "position")) typed.position() else typed.offset;
            }
        };
        return .{
            .tag = tag,
            .ptr = p,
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
            .ptr = self.ptr,
            .position_fn = self.position_fn,
        };
    }

    pub fn deinit(self: *SlotRequest) void {
        self.deinit_fn(self.ptr, self.allocator);
    }

    pub fn reset(self: *SlotRequest) void {
        self.reset_fn(self.ptr);
    }

    pub fn residentBytes(self: *const SlotRequest) u64 {
        return self.resident_bytes_fn(self.ptr);
    }
};

/// Type-erased live prefix-cache restore target (`arch/prefix.State`).
/// Every arch with prefix state already stores a pointer (e.g. `*Model`).
pub const PrefixState = struct {
    tag: Tag,
    ptr: *anyopaque,

    pub fn of(comptime tag: Tag, ptr: anytype) PrefixState {
        return .{ .tag = tag, .ptr = @ptrCast(ptr) };
    }

    pub fn as(self: PrefixState, comptime T: type) T {
        return @ptrCast(@alignCast(self.ptr));
    }
};

/// Type-erased per-`HotPrefixCache` arch state (`arch/prefix.CacheState`).
/// Lazily heap-allocated on first access by the owning arch and freed in `deinitCacheState`.
pub const PrefixCacheState = struct {
    tag: ?Tag = null,
    ptr: ?*anyopaque = null,
    deinit_fn: ?*const fn (*anyopaque, std.mem.Allocator) void = null,

    pub fn get(self: *const PrefixCacheState, comptime tag: Tag, comptime T: type) ?*const T {
        if (self.tag != tag) return null;
        const p = self.ptr orelse return null;
        return @ptrCast(@alignCast(p));
    }

    pub fn getMut(self: *PrefixCacheState, comptime tag: Tag, comptime T: type) ?*T {
        if (self.tag != tag) return null;
        const p = self.ptr orelse return null;
        return @ptrCast(@alignCast(p));
    }

    /// Lazily allocates and default-initializes `T` on the heap if empty.
    /// If already initialized for a different architecture tag, tears down the previous state first.
    pub fn ensure(self: *PrefixCacheState, comptime tag: Tag, comptime T: type, allocator: std.mem.Allocator) !*T {
        if (self.getMut(tag, T)) |p| return p;
        const p = try allocator.create(T);
        p.* = .{};
        if (self.ptr != null) self.deinit(allocator);
        const Ops = struct {
            fn destroy(raw: *anyopaque, a: std.mem.Allocator) void {
                const typed: *T = @ptrCast(@alignCast(raw));
                typed.deinit(a);
                a.destroy(typed);
            }
        };
        self.tag = tag;
        self.ptr = p;
        self.deinit_fn = &Ops.destroy;
        return p;
    }

    pub fn deinit(self: *PrefixCacheState, allocator: std.mem.Allocator) void {
        if (self.ptr) |p| {
            if (self.deinit_fn) |f| f(p, allocator);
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
