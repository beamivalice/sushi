//! Model state is shared. Each request owns its GDP matrices and append-only DSA rows.
const std = @import("std");
const api = @import("../tensor/api.zig");
const cfg = @import("mistral5_config.zig");
const types = @import("mistral5_types.zig");
const tp = @import("../tp_types.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;
const Allocator = std.mem.Allocator;

pub const ModelOpaque = types.ModelOpaque;
pub const OffloadRuntimeOpaque = types.OffloadRuntimeOpaque;
pub const GdpCache = types.GdpCache;
pub const GdpGeometry = types.GdpGeometry;
pub const GdpReplay = types.GdpReplay;
pub const Verify = struct {
    mark_pos: usize,
    gdp_cold: [max_gdp]bool = @splat(false),
    hidden: Arr,
    ids: [types.verify_max]u32 = undefined,
    n: usize,
    emb_seq: Arr = api.none,
    hidden_seq: Arr = api.none,
    // The forward slot holds a single post-state and compact replay inputs.
    gdp_state_seq: [max_gdp]GdpReplay = @splat(.{}),
    gdp_hist_seq: [max_gdp]Arr = @splat(api.none),
    gdp_count: u16 = 0,
    recorded: bool = false,

    pub fn clearSlot(v: *Verify, slot: usize) void {
        v.gdp_state_seq[slot].deinit();
        api.free(v.gdp_hist_seq[slot]);
        v.gdp_hist_seq[slot] = api.none;
    }

    pub fn commitPos(v: *const Verify, accepted: usize) !usize {
        if (accepted >= v.n) return error.SpecDecodeUnsupported;
        return v.mark_pos + accepted + 1;
    }
};

pub const Request = struct {
    spec: Spec = .{},
    dim: u32 = 3072,
    cache: Cache = .{},
    hidden: Arr = api.none,
    plain_keep_hidden: bool = true,
    verify: ?Verify = null,
    mtp_enabled: bool = false,
    limit: usize = 0,
    end_tokens: usize = 0,
    offload_rt: ?*OffloadRuntimeOpaque = null,
    offload_slot: ?u8 = null,
    last_kvp_restored_entry: u64 = 0,
    tp_led: bool = false,
    is_own: bool = false,
    /// When true (scheduler-managed slots), prefill/EOS checkpoints stay lean (GDP + hidden only)
    /// while `cache` holds the append-only DSA rows, avoiding `2x` active KV amplification during
    /// decode and `3x` EOS copy spikes; rows are attached/donated once at commit or lent for write-through.
    defer_checkpoint_rows: bool = false,

    pub fn init(_: Allocator, _: usize) !Request {
        return .{};
    }

    pub fn attachOffload(self: *Request, rt: *OffloadRuntimeOpaque) !u8 {
        self.offload_rt = rt;
        if (self.offload_slot) |slot| return slot;
        const slot = try types.callCore("offloadAllocSlot", .{rt});
        self.offload_slot = slot;
        return slot;
    }

    pub fn detachOffload(self: *Request) void {
        if (self.offload_slot) |slot| {
            if (self.offload_rt) |rt| types.callCore("offloadFreeSlot", .{ rt, slot });
            self.offload_slot = null;
        }
    }

    pub fn position(self: *const Request) usize {
        return self.cache.pos;
    }

    pub fn residentBytes(self: *const Request) u64 {
        var total = self.cache.residentBytes() + types.bytes(self.hidden);
        if (self.verify) |*v| {
            total += types.bytes(v.hidden_seq) + types.bytes(v.emb_seq);
            if (v.hidden.ctx != null and (self.hidden.ctx == null or api.core_mod.storeKey(v.hidden) != api.core_mod.storeKey(self.hidden))) total += types.bytes(v.hidden);
            for (0..v.gdp_count) |i| {
                const saved = &v.gdp_state_seq[i];
                total += types.bytes(saved.post) + types.bytes(saved.post_hist) + types.bytes(saved.z) + types.bytes(saved.decay) + types.bytes(saved.beta) + types.bytes(v.gdp_hist_seq[i]);
            }
        }
        return total;
    }

    pub fn reserveGoal(self: *const Request, needed: usize, end: usize) usize {
        if (self.verify != null) return needed;
        return types.reserveGoal(needed, if (self.cache.pos == 0) 0 else self.cache.capacity, self.limit, end);
    }

    pub fn reserve(self: *Request, need: usize) !void {
        if (need > self.limit) return error.Mistral5ContextExceeded;
        if (self.offload_rt) |rt| {
            if (self.offload_slot == null) _ = try self.attachOffload(rt);
        }
        const want_offload = self.offload_rt != null;
        if (need <= self.cache.capacity and self.cache.offload_kv == want_offload) return;
        // Only the initial forward may grow an open round, before any trace runs.
        if (self.verify) |*v| {
            if (v.recorded or need != v.mark_pos + v.n) return error.Mistral5VerifyOpen;
        }
        if (self.cache.pos != 0 and self.cache.capacity == 0) return error.Mistral5CachePositionMismatch;
        if (self.cache.capacity == 0) {
            self.cache = try Cache.initWithOffload(self.spec, need, self.mtp_enabled, want_offload);
            return;
        }
        if (self.cache.mtp != self.mtp_enabled) return error.Mistral5CacheLayoutMismatch;
        try self.cache.growRows(need, want_offload, DevicePlanes{});
    }

    pub fn dropVerify(self: *Request) void {
        if (self.verify) |*v| {
            api.free(v.hidden);
            api.free(v.emb_seq);
            api.free(v.hidden_seq);
            for (0..v.gdp_count) |i| v.clearSlot(i);
            self.verify = null;
        }
    }

    pub fn reset(self: *Request) void {
        self.dropVerify();
        api.free(self.hidden);
        self.hidden = api.none;
        // Free GPU KV/index/GDP buffers immediately on `releaseState -> request.reset()` so idle/draining
        // slots return GPU KV memory before HTTP response teardown calls `Slot.deinit()`.
        self.cache.deinit();
        self.end_tokens = 0;
        self.last_kvp_restored_entry = 0;
        // Release the offload slot immediately on `releaseState -> request.reset()` so the next
        // queued request can acquire it before HTTP response teardown calls `Slot.deinit()`.
        self.detachOffload();
    }

    pub fn clearMtpRows(self: *Request, lo: usize, hi: usize) !void {
        try self.cache.dsa[self.spec.dsa_count].clearRows(lo, hi);
        if (self.offload_rt) |rt| if (self.offload_slot) |slot| try types.callCore("offloadClearRows", .{ rt, slot, @as(u8, @intCast(self.spec.dsa_count)), lo, hi });
    }

    pub fn deinit(self: *Request) void {
        if (self.tp_led and !self.is_own) {
            tp.leader.dropReq(tp.TpReqId.fromPtr(self));
            self.tp_led = false;
        }
        self.reset();
        self.cache.deinit();
    }

    pub fn beginVerify(self: *Request, ids: []const u32) !void {
        if (self.verify != null) return error.Mistral5VerifyOpen;
        if (ids.len == 0 or ids.len > types.verify_max) return error.SpecDecodeUnsupported;
        if (self.cache.pos + ids.len > self.limit) return error.Mistral5ContextExceeded;
        if (self.spec.gdp_count > max_gdp) return error.TensorShape;
        const hidden = if (self.hidden.ctx != null) try api.retain(self.hidden) else api.none;
        self.verify = .{
            .mark_pos = self.cache.pos,
            .hidden = hidden,
            .n = ids.len,
            .gdp_count = self.spec.gdp_count,
        };
        const v = &self.verify.?;
        for (self.cache.gdp[0..v.gdp_count], 0..) |layer, i|
            v.gdp_cold[i] = self.cache.capacity == 0 or layer.cold;
        @memcpy(v.ids[0..ids.len], ids);
    }

    pub fn abortVerify(self: *Request) void {
        const v = if (self.verify) |*p| p else return;
        const mark_pos = v.mark_pos;
        for (self.cache.gdp[0..v.gdp_count], 0..) |*layer, i| {
            layer.cold = v.gdp_cold[i];
        }
        self.cache.pos = mark_pos;
        api.free(self.hidden);
        self.hidden = v.hidden;
        v.hidden = api.none;
        self.dropVerify();
        if (self.offload_rt) |rt| {
            if (self.offload_slot) |slot| types.callCore("offloadTruncateSlot", .{ rt, slot, mark_pos, mark_pos -| 1 }) catch {};
        }
    }
};

pub const GroupSpec = struct { req: *Request, ids: []const u32 };
pub const Group = struct { req: *Request, rows: usize };
pub const RestoreBinding = struct { cache_key: usize = 0, request: ?*Request = null, entry_id: u64 = 0 };

pub const max_gdp: usize = 64;
pub const max_dsa: usize = 32;
pub const fp8_kv_width: c_int = @import("mistral5_slab_layout.zig").SlabLayout.fp8_row_bytes;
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
        const g = GdpGeometry.init(self.gdp_heads);
        return @as(u64, self.gdp_count) *| (@as(u64, g.output_dim) *| types.gdp_dk +| 3 *| @as(u64, g.channels)) *| @sizeOf(f32);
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
    request: ?*Request = null,

    pub fn verifyRowsMax(_: *const @import("../model.zig").ModelConfig) usize {
        return types.mtp_max_rows;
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

pub fn requestOf(ctx: *const @import("../trunk.zig").ForwardCtx) ?*Request {
    return if (ctx.arch_ctx.get(Ctx)) |c| c.request else null;
}

pub const State = struct {
    group_sched: @import("../group_spec_policy.zig").GroupSchedState = .{},
    model: ?*ModelOpaque = null,
    /// Borrowed from model.storage.
    weights: ?*@import("../model_weights.zig").Weights = null,

    pub fn deinit(self: *State, _: std.mem.Allocator) void {
        if (self.model) |m| types.callCore("modelDeinit", .{m});
        self.group_sched.deinit();
        self.* = .{};
    }

    pub fn runsOwnModel(self: *const State) bool {
        return self.model != null;
    }

    /// The served warm's forwards are synthetic: the adaptive bias controller must not see them.
    pub fn servedWarmBegin(self: *State) void {
        const m = self.model orelse return;
        types.callCore("modelServedWarmBegin", .{m});
    }

    pub fn servedWarmEnd(self: *State) void {
        const m = self.model orelse return;
        types.callCore("modelServedWarmEnd", .{m});
    }

    pub fn specRollsBack(self: *const State) bool {
        return if (self.model) |m| types.callCore("modelMtpEnabled", .{m}) else false;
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
            const dst = try types.rows(a, start, end);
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

fn copyLayers(dst: []GdpCache, src: []const GdpCache) !void {
    std.debug.assert(dst.len == src.len);
    for (dst, src) |*to, *from| {
        to.state = if (from.cold) try reserve(api.getShape(from.state), .float32) else try api.copyOwned(from.state);
        to.hist = if (from.cold) try reserve(api.getShape(from.hist), .float32) else try api.copyOwned(from.hist);
        to.cold = from.cold;
    }
}

/// Verification only appends to KV. Restoring the cursor hides the rejected suffix.
pub const Snapshot = struct {
    gdp: [max_gdp]GdpCache = @splat(.{}),
    gdp_count: u16 = 0,
    pos: usize,

    pub fn gdpSlice(self: *const Snapshot) []const GdpCache {
        return self.gdp[0..self.gdp_count];
    }

    pub fn deinit(self: *Snapshot) void {
        for (self.gdp[0..self.gdp_count]) |*layer| layer.deinit();
        self.gdp_count = 0;
    }
};

const DevicePlanes = struct {
    pub fn rowCount(_: DevicePlanes, a: Arr) usize {
        if (a.ctx == null) return 0;
        const sh = api.getShape(a);
        return if (sh.len >= 1 and sh[0] > 0) @intCast(sh[0]) else 0;
    }
    pub fn alloc(_: DevicePlanes, n: c_int, width: c_int) !Arr {
        return reserve(&.{ n, width }, .uint8);
    }
    pub fn copy(_: DevicePlanes, dst: Arr, src: Arr, rows: usize) !void {
        try types.copyRows(dst, src, rows);
    }
    pub fn finish(_: DevicePlanes) !void {
        // Queued copies retain their sources until completion.
        if (!api.core_mod.dryOn()) try api.core_mod.sync();
    }
    pub fn free(_: DevicePlanes, a: Arr) void {
        api.free(a);
    }
};

pub const Cache = struct {
    spec: Spec = .{},
    gdp: [max_gdp]GdpCache = @splat(.{}),
    dsa: [max_dsa + 1]Dsa = @splat(.{}),
    capacity: usize = 0,
    pos: usize = 0,
    mtp: bool = false,
    offload_kv: bool = false,

    mixed_capacity: bool = false,

    /// Publish capacity only after the last layer. On failure, larger layers still
    /// contain the entire committed prefix and remain usable at the old capacity.
    pub fn growRows(self: *Cache, need: usize, offload: bool, planes: anytype) !void {
        if (self.offload_kv != offload and self.pos != 0) return error.Mistral5CacheLayoutMismatch;
        if (need == 0 or need > std.math.maxInt(c_int) or need < self.pos) return error.TensorShape;
        const target = @max(need, self.capacity);
        const n: c_int = @intCast(target);
        errdefer if (self.offload_kv and !offload) self.dropKv(planes);
        for (self.dsaSlice(), 0..) |*layer, i| {
            const need_kv = !offload and (layer.kv.ctx == null or planes.rowCount(layer.kv) != target);
            const need_index = layer.index.ctx == null or planes.rowCount(layer.index) != target;
            if (!need_kv and !need_index) continue;
            const rows = if (i == self.spec.dsa_count) self.pos -| 1 else self.pos;
            const kv = if (need_kv) try planes.alloc(n, self.kvWidth(i)) else api.none;
            errdefer if (need_kv) planes.free(kv);
            const index = if (need_index) try planes.alloc(n, index_width) else api.none;
            errdefer if (need_index) planes.free(index);
            if (rows != 0) {
                if (need_kv) try planes.copy(kv, layer.kv, rows);
                if (need_index) try planes.copy(index, layer.index, rows);
                try planes.finish();
            }
            if (need_kv) {
                planes.free(layer.kv);
                layer.kv = kv;
            }
            if (need_index) {
                planes.free(layer.index);
                layer.index = index;
            }
            self.mixed_capacity = true;
        }
        if (offload and !self.offload_kv) self.dropKv(planes);
        self.offload_kv = offload;
        self.capacity = target;
        self.mixed_capacity = false;
    }

    fn dropKv(self: *Cache, planes: anytype) void {
        for (self.dsaSlice()) |*layer| {
            planes.free(layer.kv);
            layer.kv = api.none;
        }
    }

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
        const g = GdpGeometry.init(spec.gdp_heads);
        const heads: c_int = @intCast(spec.gdp_heads);
        const ch: c_int = @intCast(g.channels);
        for (out.gdpSlice()) |*layer| {
            layer.state = try reserve(&.{ heads, types.gdp_dv, types.gdp_dk }, .float32);
            layer.hist = try reserve(&.{ 3, ch }, .float32);
            layer.cold = true;
        }
        return out;
    }

    pub fn gdpSlice(self: *Cache) []GdpCache {
        return self.gdp[0..self.spec.gdp_count];
    }

    pub fn gdpConst(self: *const Cache) []const GdpCache {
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

    /// Frees all GPU arrays owned by this cache while preserving `pos` and `spec`
    /// (used after commit donates/copies DSA rows so `residentBytes()` drops to 0 immediately
    /// while post-commit sidecar hooks can still read `pos`).
    pub fn releaseBuffersKeepPos(self: *Cache) void {
        for (self.gdp[0..self.spec.gdp_count]) |*layer| layer.deinit();
        for (self.dsa[0..self.layerCount()]) |*slot| slot.deinit();
        self.capacity = 0;
        self.mtp = false;
        self.offload_kv = false;
        self.mixed_capacity = false;
    }

    pub fn position(self: *const Cache) usize {
        return self.pos;
    }

    pub fn residentBytes(self: *const Cache) u64 {
        if (self.capacity == 0) return 0;
        if (self.mixed_capacity) {
            var total = self.fixedBytes();
            for (self.dsaConst()) |layer| total += types.bytes(layer.kv) + types.bytes(layer.index);
            return total;
        }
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
            std.mem.swap(GdpCache, a, b);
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
                if (dst.kv.ctx != null and src.kv.ctx != null) try types.copyRows(dst.kv, src.kv, committed);
                try types.copyRows(dst.index, src.index, committed);
            }
        }
        return out;
    }
};

test "Mistral slot bill covers Nano and Flash GDP histories and INT8 trunk / BF16 MTP KV" {
    const fixtures = @import("mistral5_fixtures.zig");
    var nano_cfg = try cfg.Config.parseParamsJson(std.testing.allocator, fixtures.config);
    defer nano_cfg.deinit(std.testing.allocator);
    const nano = Spec.fromConfig(&nano_cfg);
    try std.testing.expectEqual(@as(u16, 32), nano.gdp_count);
    try std.testing.expectEqual(@as(u16, 8), nano.dsa_count);
    try std.testing.expectEqual(@as(u16, 24), nano.gdp_heads);
    try std.testing.expectEqual(@as(u64, 32 * (24 * 64 * 128 + 3 * 16896) * 4), nano.fixedBytes());
    try std.testing.expectEqual(@as(u64, 8 * (576 + 132)), nano.perTokenBytes(false));
    try std.testing.expectEqual(@as(u64, 8 * (576 + 132) + (1024 + 132)), nano.perTokenBytes(true));
    try std.testing.expectEqual(fp8_kv_width, nano.kvWidth(7));
    try std.testing.expectEqual(bf16_kv_width, nano.kvWidth(8));

    var flash_cfg = try cfg.Config.parseParamsJson(std.testing.allocator, fixtures.flash_config);
    defer flash_cfg.deinit(std.testing.allocator);
    const flash = Spec.fromConfig(&flash_cfg);
    try std.testing.expectEqual(@as(u16, 40), flash.gdp_count);
    try std.testing.expectEqual(@as(u16, 12), flash.dsa_count);
    try std.testing.expectEqual(@as(u16, 40), flash.gdp_heads);
    try std.testing.expectEqual(@as(u64, 40 * (40 * 64 * 128 + 3 * 28160) * 4), flash.fixedBytes());
    try std.testing.expectEqual(@as(u64, 12 * (576 + 132)), flash.perTokenBytes(false));
    try std.testing.expectEqual(@as(u64, 12 * (576 + 132) + (1024 + 132)), flash.perTokenBytes(true));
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

test "Mistral Request.reset releases cache GPU buffers and drops residentBytes to zero immediately" {
    const plan = @import("../tensor/plan/plan_api.zig");
    const a = std.testing.allocator;
    var rec = plan.Recorder.begin(a);
    defer rec.deinit();
    var drv: plan.Driver = .{ .gpa = a };
    defer drv.deinit();
    try api.core_mod.beginRecording(.{ .dry = .{ .driver = &drv, .fill = .zeros } }, &rec);
    defer api.core_mod.endRecording() catch unreachable;

    const spec: Spec = .{ .gdp_count = 1, .dsa_count = 1, .gdp_heads = 1, .trunk_fp8_kv = true, .mtp_fp8_kv = false };
    var req: Request = .{ .spec = spec, .dim = 4, .mtp_enabled = true, .limit = 64 };
    defer req.deinit();
    try req.reserve(32);
    req.cache.pos = 16;
    try std.testing.expectEqual(@as(usize, 32), req.cache.capacity);
    try std.testing.expect(req.cache.residentBytes() > 0);
    try std.testing.expectEqual(req.cache.residentBytes(), req.residentBytes());

    req.reset();
    try std.testing.expectEqual(@as(usize, 0), req.cache.capacity);
    try std.testing.expectEqual(@as(usize, 0), req.cache.pos);
    try std.testing.expectEqual(@as(u64, 0), req.cache.residentBytes());
    try std.testing.expectEqual(@as(u64, 0), req.residentBytes());
    try std.testing.expect(req.cache.dsa[0].kv.ctx == null);
    try std.testing.expect(req.cache.dsa[0].index.ctx == null);
    try std.testing.expect(req.cache.gdp[0].state.ctx == null);

    // Re-reserving after reset works cleanly.
    try req.reserve(16);
    try std.testing.expectEqual(@as(usize, 16), req.cache.capacity);
    try std.testing.expect(req.residentBytes() > 0);
}
