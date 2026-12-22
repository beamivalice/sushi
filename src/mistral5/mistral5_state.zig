//! Model state is shared. Each request owns its GDP matrices and append-only DSA rows.
const std = @import("std");
const api = @import("../tensor/api.zig");
const cfg = @import("mistral5_config.zig");
const linear = @import("mistral5_gdp.zig");
const model_mod = @import("mistral5_model.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;

pub const max_gdp: usize = 64;
pub const max_dsa: usize = 32;
pub const fp8_kv_width: c_int = 528;
pub const bf16_kv_width: c_int = 1024;
pub const index_width: c_int = 132;

pub const Spec = struct {
    gdp_count: u16 = 32,
    dsa_count: u16 = 8,
    gdp_heads: u16 = 24,
    trunk_fp8_kv: bool = true,
    mtp_fp8_kv: bool = false,

    pub fn fromConfig(c: *const cfg.Config) Spec {
        return .{
            .gdp_count = @intCast(c.num_gdp_blocks),
            .dsa_count = @intCast(c.num_dsa_blocks),
            .gdp_heads = @intCast(c.gdp.n_v_heads),
            .trunk_fp8_kv = c.dsa.fp8_kv_cache,
            .mtp_fp8_kv = if (c.mtp) |m| m.dsa.fp8_kv_cache else false,
        };
    }

    pub fn kvWidth(self: Spec, slot: usize) c_int {
        const fp8 = if (slot < self.dsa_count) self.trunk_fp8_kv else self.mtp_fp8_kv;
        return if (fp8) fp8_kv_width else bf16_kv_width;
    }

    pub fn fixedBytes(self: Spec) u64 {
        const g = linear.Geometry.init(self.gdp_heads);
        return @as(u64, self.gdp_count) *| (@as(u64, g.output_dim) *| linear.dk +| 3 *| @as(u64, g.channels)) *| @sizeOf(f32);
    }

    pub fn perTokenBytes(self: Spec, mtp: bool) u64 {
        const trunk_kv: u64 = @intCast(if (self.trunk_fp8_kv) fp8_kv_width else bf16_kv_width);
        const mtp_kv: u64 = @intCast(if (self.mtp_fp8_kv) fp8_kv_width else bf16_kv_width);
        const trunk = @as(u64, self.dsa_count) *| (trunk_kv + index_width);
        const head: u64 = if (mtp) mtp_kv + index_width else 0;
        return trunk +| head;
    }

    pub fn indexOnlyPerTokenBytes(self: Spec, mtp: bool) u64 {
        const layers: u64 = @as(u64, self.dsa_count) + @as(u64, @intFromBool(mtp));
        return layers *| @as(u64, @intCast(index_width));
    }

    pub fn bytesFor(self: Spec, capacity: u64, mtp: bool) u64 {
        return self.fixedBytes() +| self.perTokenBytes(mtp) *| capacity;
    }

    pub fn offloadedBytesFor(self: Spec, capacity: u64, mtp: bool) u64 {
        return self.fixedBytes() +| self.indexOnlyPerTokenBytes(mtp) *| capacity;
    }
};

pub fn bytesForConfig(c: *const cfg.Config, capacity: u64, mtp: bool) u64 {
    return Spec.fromConfig(c).bytesFor(capacity, mtp);
}

pub const Ctx = struct {
    request: ?*model_mod.Request = null,

    pub fn verifyRowsMax(_: *const @import("../model.zig").ModelConfig) usize {
        return @import("mistral5_mtp.zig").max_rows;
    }
};

pub var joined_ticks_for_test: usize = 0;
pub var group_ticks_for_test: usize = 0;

const empty_state: State = .{};
const empty_ctx: Ctx = .{};

pub fn of(t: *@import("../trunk.zig").Trunk) *State {
    return t.arch_state.ensure(.mistral5, State);
}

pub fn ofConst(t: *const @import("../trunk.zig").Trunk) *const State {
    return t.arch_state.get(State) orelse &empty_state;
}

pub fn ctxOf(c: *@import("../trunk.zig").ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.mistral5, Ctx);
}

pub fn ctxOfConst(c: *const @import("../trunk.zig").ForwardCtx) *const Ctx {
    return c.arch_ctx.get(Ctx) orelse &empty_ctx;
}

pub fn requestOf(ctx: *const @import("../trunk.zig").ForwardCtx) ?*model_mod.Request {
    return if (ctx.arch_ctx.get(Ctx)) |c| c.request else null;
}

pub const State = struct {
    group_sched: @import("../group_spec_policy.zig").GroupSchedState = .{},
    model: ?*model_mod.Model = null,
    /// Borrowed from model.storage.
    weights: ?*@import("../model_weights.zig").Weights = null,

    pub fn deinit(self: *State, _: std.mem.Allocator) void {
        if (self.model) |m| m.deinit();
        self.* = .{};
    }

    pub fn runsOwnModel(self: *const State) bool {
        return self.model != null;
    }

    /// The served warm's forwards are synthetic: the adaptive bias controller must not see them.
    pub fn servedWarmBegin(self: *State) void {
        const m = self.model orelse return;
        if (m.stream) |st| st.served_warm = true;
    }

    pub fn servedWarmEnd(self: *State) void {
        const m = self.model orelse return;
        if (m.stream) |st| {
            st.served_warm = false;
            st.resetBiasAdaptive();
        }
    }

    pub fn specRollsBack(self: *const State) bool {
        return if (self.model) |m| m.mtp_enabled else false;
    }
};

fn reserve(shape: []const c_int, dt: api.Dtype) !Arr {
    return api.core_mod.handle(try api.ops_mod.reserve(shape, dt));
}

pub const Dsa = struct {
    kv: Arr = api.none,
    index: Arr = api.none,

    // Draft and prefix restore address absolute positions, including skipped priming rows.
    pub fn clearRows(self: *Dsa, start: usize, end: usize) !void {
        if (start == end) return;
        const scalar = try api.zeros(&.{1}, .uint8);
        defer api.free(scalar);
        for ([_]Arr{ self.kv, self.index }) |a| {
            if (a.ctx == null) continue;
            const dst = try model_mod.rows(a, start, end);
            defer api.free(dst);
            const zero = api.core_mod.handle(try api.ops_mod.broadcastTo(api.core_mod.of(scalar), api.getShape(dst)));
            defer api.free(zero);
            try api.copyInto(dst, zero);
        }
    }

    fn deinit(self: *Dsa) void {
        api.free(self.kv);
        api.free(self.index);
        self.* = .{};
    }
};

fn copyLayers(dst: []linear.Cache, src: []const linear.Cache) !void {
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*to, *from| {
        to.state = if (from.cold) try reserve(api.getShape(from.state), .float32) else try api.copyOwned(from.state);
        to.hist = if (from.cold) try reserve(api.getShape(from.hist), .float32) else try api.copyOwned(from.hist);
        to.cold = from.cold;
    }
}

/// Verification only appends to KV. Restoring the cursor hides the rejected suffix.
pub const Snapshot = struct {
    gdp: [max_gdp]linear.Cache = @splat(.{}),
    gdp_count: u16 = 0,
    pos: usize,

    pub fn gdpSlice(self: *const Snapshot) []const linear.Cache {
        return self.gdp[0..self.gdp_count];
    }

    pub fn deinit(self: *Snapshot) void {
        for (self.gdp[0..self.gdp_count]) |*layer| layer.deinit();
        self.gdp_count = 0;
    }
};

pub const Cache = struct {
    spec: Spec = .{},
    gdp: [max_gdp]linear.Cache = @splat(.{}),
    dsa: [max_dsa + 1]Dsa = @splat(.{}),
    capacity: usize = 0,
    pos: usize = 0,
    mtp: bool = false,
    offload_kv: bool = false,

    fn allocateRows(spec: Spec, capacity: usize, mtp: bool, offload_kv: bool) !Cache {
        if (capacity == 0 or capacity > std.math.maxInt(c_int) or spec.gdp_count > max_gdp or spec.dsa_count > max_dsa or spec.gdp_heads == 0)
            return error.TensorShape;
        const n: c_int = @intCast(capacity);
        var out: Cache = .{ .spec = spec, .capacity = capacity, .mtp = mtp, .offload_kv = offload_kv };
        errdefer out.deinit();
        for (out.dsa[0..out.layerCount()], 0..) |*slot, i| {
            slot.kv = if (offload_kv) api.none else try reserve(&.{ n, spec.kvWidth(i) }, .uint8);
            slot.index = try reserve(&.{ n, index_width }, .uint8);
        }
        return out;
    }

    pub fn init(spec: Spec, capacity: usize, mtp: bool) !Cache {
        return initWithOffload(spec, capacity, mtp, false);
    }

    pub fn initWithOffload(spec: Spec, capacity: usize, mtp: bool, offload_kv: bool) !Cache {
        var out = try allocateRows(spec, capacity, mtp, offload_kv);
        errdefer out.deinit();
        const g = linear.Geometry.init(spec.gdp_heads);
        const heads: c_int = @intCast(spec.gdp_heads);
        const ch: c_int = @intCast(g.channels);
        for (out.gdpSlice()) |*layer| {
            layer.state = try reserve(&.{ heads, linear.dv, linear.dk }, .float32);
            layer.hist = try reserve(&.{ 3, ch }, .float32);
            layer.cold = true;
        }
        return out;
    }

    pub fn gdpSlice(self: *Cache) []linear.Cache {
        return self.gdp[0..self.spec.gdp_count];
    }

    pub fn gdpConst(self: *const Cache) []const linear.Cache {
        return self.gdp[0..self.spec.gdp_count];
    }

    pub fn layerCount(self: *const Cache) usize {
        return @as(usize, self.spec.dsa_count) + @as(usize, @intFromBool(self.mtp));
    }

    pub fn dsaSlice(self: *Cache) []Dsa {
        return self.dsa[0..self.layerCount()];
    }

    pub fn dsaConst(self: *const Cache) []const Dsa {
        return self.dsa[0..self.layerCount()];
    }

    pub fn kvWidth(self: *const Cache, slot: usize) c_int {
        return self.spec.kvWidth(slot);
    }

    pub fn fixedBytes(self: *const Cache) u64 {
        return self.spec.fixedBytes();
    }

    pub fn deinit(self: *Cache) void {
        for (self.gdp[0..self.spec.gdp_count]) |*layer| layer.deinit();
        for (self.dsa[0..self.layerCount()]) |*slot| slot.deinit();
        self.* = .{};
    }

    pub fn position(self: *const Cache) usize {
        return self.pos;
    }

    pub fn residentBytes(self: *const Cache) u64 {
        if (self.capacity == 0) return 0;
        return if (self.offload_kv) self.spec.offloadedBytesFor(self.capacity, self.mtp) else self.spec.bytesFor(self.capacity, self.mtp);
    }

    pub fn reset(self: *Cache) void {
        self.pos = 0;
        for (self.gdpSlice()) |*layer| layer.cold = true;
    }

    pub fn advance(self: *Cache, rows: usize) !void {
        if (rows > self.capacity -| self.pos) return error.TensorShape;
        self.pos += rows;
    }

    pub fn snapshot(self: *const Cache) !Snapshot {
        if (self.capacity == 0) return error.TensorShape;
        var mark: Snapshot = .{ .gdp_count = self.spec.gdp_count, .pos = self.pos };
        errdefer mark.deinit();
        try copyLayers(mark.gdp[0..mark.gdp_count], self.gdpConst());
        return mark;
    }

    /// Consumes a mark taken on this slot before appending verification rows.
    pub fn restore(self: *Cache, mark: *Snapshot) void {
        std.debug.assert(mark.pos <= self.capacity and mark.gdp_count == self.spec.gdp_count);
        if (mark.gdp_count > 0) std.debug.assert(mark.gdp[0].state.ctx != null);
        self.pos = mark.pos;
        for (self.gdpSlice(), mark.gdp[0..mark.gdp_count]) |*a, *b| {
            std.mem.swap(linear.Cache, a, b);
        }
        mark.deinit();
    }

    pub fn clone(self: *const Cache) !Cache {
        if (self.capacity == 0) return .{ .spec = self.spec };
        var out = try allocateRows(self.spec, self.capacity, self.mtp, self.offload_kv);
        errdefer out.deinit();
        try copyLayers(out.gdpSlice(), self.gdpConst());
        out.pos = self.pos;
        const n = self.pos;
        if (n != 0) {
            for (out.dsaSlice(), self.dsaConst(), 0..) |*dst, *src, i| {
                const committed = if (i == self.spec.dsa_count) n - 1 else n;
                if (committed == 0) continue;
                if (dst.kv.ctx != null and src.kv.ctx != null) try model_mod.copyRows(dst.kv, src.kv, committed);
                try model_mod.copyRows(dst.index, src.index, committed);
            }
        }
        return out;
    }
};

test "Mistral slot bill covers Nano and Flash GDP histories and FP8 trunk / BF16 MTP KV" {
    const fixtures = @import("mistral5_fixtures.zig");
    var nano_cfg = try cfg.Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer nano_cfg.deinit(std.testing.allocator);
    const nano = Spec.fromConfig(&nano_cfg);
    try std.testing.expectEqual(@as(u16, 32), nano.gdp_count);
    try std.testing.expectEqual(@as(u16, 8), nano.dsa_count);
    try std.testing.expectEqual(@as(u16, 24), nano.gdp_heads);
    try std.testing.expectEqual(@as(u64, 32 * (24 * 64 * 128 + 3 * 16896) * 4), nano.fixedBytes());
    try std.testing.expectEqual(@as(u64, 8 * (528 + 132)), nano.perTokenBytes(false));
    try std.testing.expectEqual(@as(u64, 8 * (528 + 132) + (1024 + 132)), nano.perTokenBytes(true));
    try std.testing.expectEqual(fp8_kv_width, nano.kvWidth(7));
    try std.testing.expectEqual(bf16_kv_width, nano.kvWidth(8));

    var flash_cfg = try cfg.Config.parseParamsJson(std.testing.allocator, fixtures.flash_config);
    defer flash_cfg.deinit(std.testing.allocator);
    const flash = Spec.fromConfig(&flash_cfg);
    try std.testing.expectEqual(@as(u16, 40), flash.gdp_count);
    try std.testing.expectEqual(@as(u16, 12), flash.dsa_count);
    try std.testing.expectEqual(@as(u16, 40), flash.gdp_heads);
    try std.testing.expectEqual(@as(u64, 40 * (40 * 64 * 128 + 3 * 28160) * 4), flash.fixedBytes());
    try std.testing.expectEqual(@as(u64, 12 * (528 + 132)), flash.perTokenBytes(false));
    try std.testing.expectEqual(@as(u64, 12 * (528 + 132) + (1024 + 132)), flash.perTokenBytes(true));
    try std.testing.expectEqual(fp8_kv_width, flash.kvWidth(11));
    try std.testing.expectEqual(bf16_kv_width, flash.kvWidth(12));
}

test "Mistral slot rejects overrun and invalidates active GDP state on reset" {
    const flash: Spec = .{ .gdp_count = 40, .dsa_count = 12, .gdp_heads = 40, .trunk_fp8_kv = true, .mtp_fp8_kv = false };
    var slot: Cache = .{ .spec = flash, .capacity = 4, .mtp = true };
    try std.testing.expectEqual(@as(usize, 40), slot.gdpSlice().len);
    try std.testing.expectEqual(@as(usize, 13), slot.dsaSlice().len);
    try slot.advance(4);
    try expectError(error.TensorShape, slot.advance(1));
    try std.testing.expectEqual(@as(usize, 4), slot.position());
    slot.reset();
    try std.testing.expectEqual(@as(usize, 0), slot.position());
    for (slot.gdpSlice()) |layer| try std.testing.expect(layer.cold);
}
