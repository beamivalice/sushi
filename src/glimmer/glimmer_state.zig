//! Per-request hybrid KV cache state (39 SWA-2048 BF16 rings + 13 Global NoPE caches)
//! and shared `State` / `Ctx` carrier types for Muse-Glimmer-1.5.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");

pub const Arr = api.Arr;
pub const Config = cfg.Config;
pub const GlobalKvMode = types.GlobalKvMode;
pub const ModelOpaque = types.ModelOpaque;

pub const Spec = struct {
    swa_count: u16 = 39,
    full_count: u16 = 13,
    n_kv_heads: u16 = 2,
    head_dim: u16 = 128,
    sliding_window: u32 = 2048,
    ring_cap: u32 = 2048 + cfg.swa_chunk_slack,
    kv_mode: GlobalKvMode = .sym_i8_gs16,

    pub fn fromConfig(c: *const Config, kv_mode: GlobalKvMode) Spec {
        return .{
            .swa_count = @intCast(c.num_sliding_layers),
            .full_count = @intCast(c.num_full_layers),
            .n_kv_heads = @intCast(c.num_key_value_heads),
            .head_dim = @intCast(c.head_dim),
            .sliding_window = c.sliding_window,
            .ring_cap = c.swaRingCapacity(),
            .kv_mode = kv_mode,
        };
    }

    pub fn swaRowBytes(self: Spec) c_int {
        return @intCast(@as(u32, self.n_kv_heads) * @as(u32, self.head_dim) * 4);
    }

    pub fn globalRowBytes(self: Spec) c_int {
        return @intCast(self.kv_mode.rowBytes(self.n_kv_heads, self.head_dim));
    }

    pub fn swaFixedBytes(self: Spec) u64 {
        return @as(u64, self.swa_count) *| @as(u64, self.ring_cap) *| @as(u64, @intCast(self.swaRowBytes()));
    }

    pub fn globalBytesPerToken(self: Spec) u64 {
        return @as(u64, self.full_count) *| @as(u64, @intCast(self.globalRowBytes()));
    }
};

pub const Cache = struct {
    spec: Spec = .{},
    swa: [types.max_swa_layers]Arr = @splat(api.none),
    global: [types.max_full_layers]Arr = @splat(api.none),
    capacity: usize = 0,
    pos: usize = 0,

    pub fn init(spec: Spec, global_cap: usize) !Cache {
        if (spec.swa_count > types.max_swa_layers or spec.full_count > types.max_full_layers) {
            return error.GlimmerUnsupportedGeometry;
        }
        var self: Cache = .{ .spec = spec, .capacity = global_cap, .pos = 0 };
        errdefer self.deinit();
        const swa_rb = spec.swaRowBytes();
        const ring_c: c_int = @intCast(spec.ring_cap);
        for (0..spec.swa_count) |i| {
            self.swa[i] = try api.zerosOnGpu(&.{ ring_c, swa_rb }, .uint8);
        }
        if (global_cap > 0) {
            const g_rb = spec.globalRowBytes();
            const gc: c_int = std.math.cast(c_int, global_cap) orelse return error.GlimmerContextExceeded;
            for (0..spec.full_count) |i| {
                self.global[i] = try api.zerosOnGpu(&.{ gc, g_rb }, .uint8);
            }
        }
        return self;
    }

    pub fn swaSlice(self: *Cache) []Arr {
        return self.swa[0..self.spec.swa_count];
    }

    pub fn swaConst(self: *const Cache) []const Arr {
        return self.swa[0..self.spec.swa_count];
    }

    pub fn globalSlice(self: *Cache) []Arr {
        return self.global[0..self.spec.full_count];
    }

    pub fn globalConst(self: *const Cache) []const Arr {
        return self.global[0..self.spec.full_count];
    }

    pub fn residentBytes(self: *const Cache) u64 {
        var total: u64 = 0;
        for (self.swaConst()) |a| total += types.bytes(a);
        for (self.globalConst()) |a| total += types.bytes(a);
        return total;
    }

    pub fn advance(self: *Cache, n: usize) !void {
        const next_pos = std.math.add(usize, self.pos, n) catch return error.GlimmerContextExceeded;
        if (self.spec.full_count > 0 and next_pos > self.capacity) return error.GlimmerContextExceeded;
        self.pos = next_pos;
    }

    pub fn reset(self: *Cache) void {
        self.pos = 0;
    }

    pub fn deinit(self: *Cache) void {
        for (0..self.spec.swa_count) |i| {
            api.free(self.swa[i]);
            self.swa[i] = api.none;
        }
        for (0..self.spec.full_count) |i| {
            api.free(self.global[i]);
            self.global[i] = api.none;
        }
        self.capacity = 0;
        self.pos = 0;
    }
};

pub const Request = struct {
    spec: Spec = .{},
    cache: Cache = .{},
    limit: usize = 1_048_576,
    dflash: ?*types.DFlash2StateOpaque = null,
    verify_start_pos: ?usize = null,
    verify_taps: [types.max_tap_layers]Arr = @splat(api.none),
    verify_tap_count: usize = 0,

    pub fn initFor(c: *const Config, kv_mode: GlobalKvMode) Request {
        const spec = Spec.fromConfig(c, kv_mode);
        return .{
            .spec = spec,
            .cache = .{ .spec = spec },
            .limit = c.max_position_embeddings,
        };
    }

    pub fn position(self: *const Request) usize {
        return self.cache.pos;
    }

    pub fn residentBytes(self: *const Request) u64 {
        const df_b: u64 = if (self.dflash) |df| types.callCore("dflashStateBytes", .{df}) else 0;
        return self.cache.residentBytes() +| df_b;
    }

    pub fn clearVerify(self: *Request) void {
        for (self.verify_taps[0..self.verify_tap_count]) |*a| {
            api.free(a.*);
            a.* = api.none;
        }
        self.verify_tap_count = 0;
        self.verify_start_pos = null;
    }

    pub fn reserve(self: *Request, need: usize) !void {
        if (need > self.limit) return error.GlimmerContextExceeded;
        const have_swa = self.spec.swa_count == 0 or self.cache.swa[0].ctx != null;
        if (have_swa and (self.spec.full_count == 0 or need <= self.cache.capacity)) return;

        // Initial planned reservation uses exact planned capacity (floored at 256); dynamic
        // post-init growth steps in 256-row quanta so we never overshoot planned bills by 2x.
        const next_cap: usize = if (self.spec.full_count == 0)
            0
        else if (self.cache.capacity == 0)
            @min(@max(need, 256), self.limit)
        else
            @min(((need +| 255) / 256) *| 256, self.limit);

        if (!have_swa) {
            var next = try Cache.init(self.spec, next_cap);
            errdefer next.deinit();
            self.cache.deinit();
            self.cache = next;
            return;
        }

        // SWA rings already exist (or swa_count == 0); ensure cache.spec stays synced and grow
        // one global layer at a time so peak copy overhead is 1 global layer (and any partial
        // failure leaves every layer's rows 0..pos intact).
        self.cache.spec = self.spec;
        const g_rb = self.spec.globalRowBytes();
        const gc: c_int = std.math.cast(c_int, next_cap) orelse return error.GlimmerContextExceeded;
        for (0..self.spec.full_count) |i| {
            if (self.cache.global[i].ctx != null and api.getShape(self.cache.global[i])[0] >= gc) continue;
            const grown = try api.zerosOnGpu(&.{ gc, g_rb }, .uint8);
            errdefer api.free(grown);
            if (self.cache.pos > 0 and self.cache.global[i].ctx != null) {
                try types.copyRows(grown, self.cache.global[i], self.cache.pos);
            }
            api.free(self.cache.global[i]);
            self.cache.global[i] = grown;
        }
        self.cache.capacity = next_cap;
    }

    pub fn reset(self: *Request) void {
        self.clearVerify();
        self.cache.reset();
        if (self.dflash) |df| types.callCore("dflashStateReset", .{ df, 0 });
    }

    pub fn deinit(self: *Request) void {
        self.clearVerify();
        if (self.dflash) |df| {
            types.callCore("dflashStateDeinit", .{df});
            self.dflash = null;
        }
        self.cache.deinit();
    }
};

pub const Group = struct {
    req: *Request,
    rows: usize,
};

pub const State = struct {
    group_sched: @import("../group_spec_policy.zig").GroupSchedState = .{},
    model: ?*ModelOpaque = null,
    weights: ?*trunk.Weights = null,

    pub fn ctx(_: *State) Ctx {
        return .{};
    }

    pub fn runsOwnModel(self: *const State) bool {
        return self.model != null;
    }

    pub fn deinit(self: *State, _: std.mem.Allocator) void {
        if (self.model) |m| {
            types.callCore("modelDeinit", .{m});
        }
        self.* = .{};
    }
};

pub const Ctx = struct {
    request: ?*Request = null,

    pub fn verifyRowsMax(_: *const @import("../model.zig").ModelConfig) u8 {
        return types.dflash2_max_rows;
    }
};

pub fn of(xfm: *trunk.Trunk) *State {
    return xfm.arch_state.ensure(.glimmer, State);
}

pub fn ofConst(xfm: *const trunk.Trunk) *const State {
    const empty: State = .{};
    return xfm.arch_state.get(State) orelse &empty;
}

pub fn ctxOf(c: *trunk.ForwardCtx) *Ctx {
    return c.arch_ctx.ensure(.glimmer, Ctx);
}

pub fn requestOf(c: *const trunk.ForwardCtx) ?*Request {
    const g = c.arch_ctx.get(Ctx) orelse return null;
    return g.request;
}
