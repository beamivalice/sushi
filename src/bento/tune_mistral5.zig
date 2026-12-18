//! Mistral 5 PAIR1 tuning. Checkpoint wide inputs and the Metal routed sum for block replay.
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;
const types = @import("tune_types.zig");
const m5 = @import("tune_m5_ops.zig");
const nax = @import("tune_m5_nax.zig");
const tune = @import("tune_ops.zig");
const metal = @import("metal_ctx.zig");
const host = @import("mlx_host");
const wire = host.mistral5_pack;
const optim = @import("tune_optim.zig");
const pack = @import("pack.zig");
const A = std.mem.Allocator;
const Arena = std.heap.ArenaAllocator;
const Bytes = []const u8;
const Buf = types.ParamBuf;
const fmt = std.fmt.allocPrint;
const testing = std.testing;

const GiB: usize = 1 << 30;
const default_max_super_tokens: usize = 8192;
const default_ckpt_budget_bytes: usize = 16 * GiB;
const default_gdp_state_budget_bytes: usize = 4 * GiB;

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}

fn fl(i: usize) f32 {
    return @floatFromInt(i);
}

fn zeros(a: A, n: usize) ![]f32 {
    const x = try a.alloc(f32, n);
    @memset(x, 0);
    return x;
}

fn roundB(x: f32) f32 {
    return wire.fromBf(wire.bf(x));
}

fn store(dst: []u8, dt: Bytes, i: usize, x: f32) void {
    if (eq(dt, "F32")) {
        std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(x), .little);
    } else {
        const bits: u16 = if (eq(dt, "BF16")) wire.bf(x) else @bitCast(@as(f16, @floatCast(x)));
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], bits, .little);
    }
}

const Config = struct {
    dim: usize,
    n_layers: usize,
    hidden_dim: usize,
    vocab_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    norm_eps: f32,
    hybrid_layer_pattern: Bytes,
    squared_relu_tanh_clamp_scale: f32,
    residual: struct { wide_residual: struct { num_residuals: usize, retention: struct { max_forget: f32 } } },
    gdp: struct { n_qk_heads: usize, n_v_heads: usize, qk_head_dim: usize, v_head_dim: usize, conv_kernel_size: usize, num_householder: usize, decay: ?struct { lower_bound: ?f32 = null } = null },
    dsa: struct { topk: usize, n_heads: usize, head_dim: usize, norm_eps: f32, fp8_indexer: bool, fp8_kv_cache: bool },
    moe: struct { num_experts: usize, num_experts_per_tok: usize, expert_latent_dim: usize, expert_hidden_dim: usize, num_shared_experts: usize, routed_scale: f32, router_bias_space: enum { score, logit } },
    sushi_mistral5_pack: ?struct { expert_format: Bytes, trunk_codec: Bytes, output_codec: Bytes, embedding_codec: Bytes, codebook: Bytes = "pair1", codebook_table: Bytes = "pair1-w16-v1", window: usize = 16, tile_order: Bytes = "pair_major" } = null,
    fn check(c: Config) !void {
        if (c.n_layers != c.hybrid_layer_pattern.len) return error.InvalidHybridPattern;
        for ([_]f32{ c.moe.routed_scale, c.dsa.norm_eps, c.norm_eps }) |value| {
            if (!(value > 0) or !std.math.isFinite(value)) return error.InvalidGeometry;
        }
        if (c.moe.expert_latent_dim > 2048 or
            c.moe.expert_hidden_dim > 7168 or
            c.moe.num_experts_per_tok > 16) return error.InvalidGeometry;
        if (c.gdp.decay) |decay| if (decay.lower_bound) |bound| if (bound > 0 or !std.math.isFinite(bound)) return error.InvalidGeometry;
        if (c.sushi_mistral5_pack) |p| if (!eq(p.expert_format, "pair1") or
            !eq(p.trunk_codec, "fast6_g1") or !eq(p.output_codec, "fast6_g1") or !eq(p.embedding_codec, "fast6_g1") or
            !eq(p.codebook, "pair1") or
            !eq(p.codebook_table, "pair1-w16-v1") or
            p.window != 16 or
            !eq(p.tile_order, "pair_major")) return error.InvalidMistral5Pack;
        if (c.hybrid_layer_pattern.len == 0 or
            c.hybrid_layer_pattern.len > 256 or
            c.n_kv_heads != 1 or
            c.residual.wide_residual.num_residuals != 3 or
            c.gdp.n_qk_heads != c.gdp.n_v_heads or
            c.moe.num_experts_per_tok > c.moe.num_experts or
            c.moe.num_experts > 512 or
            c.squared_relu_tanh_clamp_scale != 16 or
            c.gdp.conv_kernel_size != 4 or c.gdp.qk_head_dim > 128 or c.gdp.num_householder > 3 or
            (c.dsa.fp8_kv_cache and c.head_dim % 128 != 0) or
            !(c.residual.wide_residual.retention.max_forget >= 0 and c.residual.wide_residual.retention.max_forget <= 1)) return error.InvalidGeometry;
        for ([_]usize{
            c.dim,
            c.hidden_dim,
            c.vocab_size,
            c.n_heads,
            c.head_dim,
            c.gdp.n_v_heads,
            c.gdp.qk_head_dim,
            c.gdp.v_head_dim,
            c.gdp.conv_kernel_size,
            c.gdp.num_householder,
            c.dsa.topk,
            c.dsa.n_heads,
            c.dsa.head_dim,
            c.moe.num_experts_per_tok,
            c.moe.expert_latent_dim,
            c.moe.expert_hidden_dim,
            c.moe.num_shared_experts,
        }) |d| if (d == 0 or
            d > 1 << 20) return error.InvalidGeometry;
    }
};

const Tensor = struct {
    name: Bytes,
    dt: Bytes,
    shape: []const usize,
    raw: Bytes,
    fn at(w: Tensor, i: usize) f32 {
        if (eq(w.dt, "F32")) return @bitCast(std.mem.readInt(u32, w.raw[i * 4 ..][0..4], .little));
        const v = std.mem.readInt(u16, w.raw[i * 2 ..][0..2], .little);
        return if (eq(w.dt, "BF16")) wire.fromBf(v) else @as(f16, @bitCast(v));
    }
};

const Weight = struct {
    tensor: Tensor,
    idx: ?usize = null,
    scalar: ?usize = null,
    first: ?usize = null,
    add: bool = false,
    fn count(w: Weight) usize {
        return w.tensor.raw.len / @as(usize, if (eq(w.tensor.dt, "F32")) 4 else 2);
    }
    fn keep(w: Weight, m: *Model, i: usize) f32 {
        return if (w.first) |base| m.keep[base + i / w.tensor.shape[1]] else 1;
    }
    fn value(w: Weight, m: *Model, p: []const Buf, i: usize) f32 {
        const base = w.tensor.at(i);
        const d = if (w.idx) |j| p[j].data[i] else 0;
        const s = if (w.scalar) |j| p[j].data[0] else 1;
        const x = if (w.add) base + d else base * (1 + w.keep(m, i) * ((1 + d) * s - 1));
        if (eq(w.tensor.dt, "BF16")) return roundB(x);
        if (eq(w.tensor.dt, "F16")) return @floatCast(@as(f16, @floatCast(x)));
        return x;
    }
};

const Linear = struct { codes: Tensor, sc: Weight, k: usize, n: usize };
const Conn = struct { read: Weight, write: Weight, ret: Weight, norm: Weight };
const Mlp = struct { up: Linear, down: Linear };
const Pair = struct { codes: Tensor, u: Weight, v: Weight };
const Group = struct { start: usize, count: usize, up: Pair, down: Pair };
const Moe = struct { reader: Weight, pre: Weight, gate: Weight, bias: Weight, down: Linear, up: Linear, norm: Weight, groups: []Group };
const GDP = struct { gate: Linear, decay: Linear, beta: Linear, a: Weight, bias: Weight, norm: Weight, conv: [3]Tensor, conv_f32: [3][]f32 = .{ &.{}, &.{}, &.{} } };
const Indexer = struct { q: Linear, k: Weight, w: Weight, qn: Weight, qb: Weight, kn: Weight, kb: Weight };
const Ffn = struct { conn: Conn, mlp: Mlp, moe: ?Moe };
const Layer = struct { conn: Conn, q: Linear, k: Linear, v: Linear, o: Linear, mixer: union(enum) { gdp: GDP, dsa: Indexer }, ffn: ?Ffn = null };
const Mapping = struct { data: []align(std.heap.page_size_min) const u8, tuned: bool = false, mtl: ?metal.metal.Buffer = null };

const Prof = struct {
    enabled: bool = false,
    fwd_trunk: f64 = 0,
    fwd_moe: f64 = 0,
    fwd_head: f64 = 0,
    bwd_head: f64 = 0,
    bwd_moe: f64 = 0,
    bwd_trunk: f64 = 0,
    ckpt: f64 = 0,
    grad_accum: f64 = 0,

    fn start(self: Prof, io: std.Io) std.Io.Timestamp {
        return if (self.enabled) std.Io.Timestamp.now(io, .awake) else .{ .nanoseconds = 0 };
    }

    fn stop(self: Prof, io: std.Io, ts: std.Io.Timestamp, dst: *f64) void {
        if (!self.enabled) return;
        dst.* += elapsed(io, ts);
    }

    fn report(self: Prof, tokens: usize, super_k: usize, n_windows: usize) void {
        if (!self.enabled) return;
        std.debug.print(
            "[tune-m5-prof] tok={d} win={d} super_k={d} fwd_trunk={d:.3}s fwd_moe={d:.3}s fwd_head={d:.3}s bwd_head={d:.3}s bwd_moe={d:.3}s bwd_trunk={d:.3}s ckpt={d:.3}s grad_accum={d:.3}s\n",
            .{ tokens, n_windows, super_k, self.fwd_trunk, self.fwd_moe, self.fwd_head, self.bwd_head, self.bwd_moe, self.bwd_trunk, self.ckpt, self.grad_accum },
        );
    }
};

const MemoryPlan = struct {
    n_blocks: usize = 0,
    n_moe_layers: usize = 0,
    ckpt_bytes_per_token: usize = 0,
    gdp_state_bytes_per_token: usize = 0,
    resident_budget_bytes: usize = 0,
    ckpt_budget_bytes: usize = default_ckpt_budget_bytes,
    streaming_codes: bool = false,
    max_super_tokens: usize = default_max_super_tokens,

    fn init(c: Config, resident_codes_gb: ?f64, working_set_bytes: usize, pack_code_bytes: usize, executing: bool) !MemoryPlan {
        const pattern = c.hybrid_layer_pattern;
        const n_blocks = std.mem.countScalar(u8, pattern, 'M') + std.mem.countScalar(u8, pattern, '*');
        const n_moe_layers = std.mem.countScalar(u8, pattern, 'E');
        const has_gdp = std.mem.indexOfScalar(u8, pattern, 'M') != null;
        const stream_bytes_per_tok = (n_blocks + 1) * 3 * c.dim * @sizeOf(f32);
        const routed_bytes_per_tok = n_moe_layers * c.moe.expert_latent_dim * @sizeOf(f32);
        // Account for CkptPool's `embeds` ([T, dim]) and `dy` ([T, 3*dim]) allocations too.
        const aux_bytes_per_tok = 4 * c.dim * @sizeOf(f32);
        const ckpt_bytes_per_token = stream_bytes_per_tok + routed_bytes_per_tok + aux_bytes_per_tok;
        const gdp_state_bytes_per_token = if (has_gdp)
            c.gdp.n_v_heads * c.gdp.qk_head_dim * c.gdp.v_head_dim * @sizeOf(f32)
        else
            0;
        const resident_budget_bytes: usize = if (!executing) 0 else if (resident_codes_gb) |gb| blk: {
            if (!(gb >= 0 and gb < 0x1p34)) return error.InvalidBudget;
            break :blk @intFromFloat(gb * @as(f64, @floatFromInt(GiB)));
        } else working_set_bytes -| (60 * GiB);
        const ckpt_budget = if (working_set_bytes > 0)
            @min(default_ckpt_budget_bytes, @max(2 * GiB, working_set_bytes / 12))
        else
            default_ckpt_budget_bytes;
        const max_tok_by_ckpt = if (ckpt_bytes_per_token > 0) @max(@as(usize, 1), ckpt_budget / ckpt_bytes_per_token) else default_max_super_tokens;
        return .{
            .n_blocks = n_blocks,
            .n_moe_layers = n_moe_layers,
            .ckpt_bytes_per_token = ckpt_bytes_per_token,
            .gdp_state_bytes_per_token = gdp_state_bytes_per_token,
            .resident_budget_bytes = resident_budget_bytes,
            .ckpt_budget_bytes = ckpt_budget,
            .streaming_codes = executing and pack_code_bytes > resident_budget_bytes,
            .max_super_tokens = @min(default_max_super_tokens, max_tok_by_ckpt),
        };
    }

    fn superBatchWindows(self: MemoryPlan, seq_len: usize, batch_size: usize) usize {
        if (batch_size <= 1 or seq_len == 0) return batch_size;
        const by_tok = @max(@as(usize, 1), self.max_super_tokens / seq_len);
        return @min(batch_size, by_tok);
    }

    fn recomputeGdpState(self: MemoryPlan, win_count: usize, win_len: usize) bool {
        if (self.gdp_state_bytes_per_token == 0 or win_count == 0 or win_len == 0) return false;
        const need = std.math.mul(usize, win_count * win_len, self.gdp_state_bytes_per_token) catch return true;
        return need > default_gdp_state_budget_bytes;
    }

    fn recomputeGdpStateTokens(self: MemoryPlan, total_tokens: usize) bool {
        if (self.gdp_state_bytes_per_token == 0 or total_tokens == 0) return false;
        const need = std.math.mul(usize, total_tokens, self.gdp_state_bytes_per_token) catch return true;
        return need > default_gdp_state_budget_bytes;
    }
};

const CkptSlot = struct {
    stream: []f32 = &.{},
    routed_sum: []f32 = &.{},
};

const CkptPool = struct {
    // Training checkpoint pool (`layers.len + 1` slots + `embeds` + `dy` + optional GPU `routed_sum`).
    slots: []CkptSlot = &.{},
    embeds: []f32 = &.{},
    dy: []f32 = &.{},
    train_cap_tokens: usize = 0,
    has_routed: bool = false,
    // Separate 1-slot eval pool (`eval_stream` + `eval_embeds`) so long eval windows never
    // carry over into training slots and training slots never expand during eval.
    eval_stream: []f32 = &.{},
    eval_embeds: []f32 = &.{},
    eval_cap_tokens: usize = 0,
    alloc_count: usize = 0,

    fn freeTrain(self: *CkptPool, a: A) void {
        for (self.slots) |slot| {
            if (slot.stream.len > 0) a.free(slot.stream);
            if (slot.routed_sum.len > 0) a.free(slot.routed_sum);
        }
        if (self.slots.len > 0) a.free(self.slots);
        if (self.embeds.len > 0) a.free(self.embeds);
        if (self.dy.len > 0) a.free(self.dy);
        self.slots = &.{};
        self.embeds = &.{};
        self.dy = &.{};
        self.train_cap_tokens = 0;
        self.has_routed = false;
    }

    fn freeEval(self: *CkptPool, a: A) void {
        if (self.eval_stream.len > 0) a.free(self.eval_stream);
        if (self.eval_embeds.len > 0) a.free(self.eval_embeds);
        self.eval_stream = &.{};
        self.eval_embeds = &.{};
        self.eval_cap_tokens = 0;
    }

    fn deinit(self: *CkptPool, a: A) void {
        self.freeTrain(a);
        self.freeEval(a);
        self.* = .{};
    }

    fn trainAllocatedBytes(self: CkptPool) usize {
        var total: usize = 0;
        for (self.slots) |slot| {
            total += slot.stream.len * @sizeOf(f32);
            total += slot.routed_sum.len * @sizeOf(f32);
        }
        total += self.embeds.len * @sizeOf(f32);
        total += self.dy.len * @sizeOf(f32);
        return total;
    }

    fn evalAllocatedBytes(self: CkptPool) usize {
        return (self.eval_stream.len + self.eval_embeds.len) * @sizeOf(f32);
    }

    fn allocatedBytes(self: CkptPool) usize {
        return self.trainAllocatedBytes() + self.evalAllocatedBytes();
    }

    fn evalBytesFor(c: Config, tokens: usize) !usize {
        const elems = try std.math.mul(usize, tokens, try std.math.mul(usize, 4, c.dim));
        return std.math.mul(usize, elems, @sizeOf(f32));
    }

    fn trainBytesFor(layers: []const Layer, c: Config, tokens: usize, need_routed: bool) !usize {
        var moe_layers: usize = 0;
        if (need_routed) {
            for (layers) |l| if (l.ffn != null and l.ffn.?.moe != null) {
                moe_layers += 1;
            };
        }
        const stream_per_tok = try std.math.mul(usize, layers.len + 1, try std.math.mul(usize, 3, c.dim));
        const routed_per_tok = try std.math.mul(usize, moe_layers, c.moe.expert_latent_dim);
        const aux_per_tok = try std.math.mul(usize, 4, c.dim);
        const elems_per_tok = try std.math.add(usize, try std.math.add(usize, stream_per_tok, routed_per_tok), aux_per_tok);
        const elems = try std.math.mul(usize, tokens, elems_per_tok);
        return std.math.mul(usize, elems, @sizeOf(f32));
    }

    fn ensure(self: *CkptPool, a: A, layers: []const Layer, c: Config, need_tokens: usize, training: bool, has_gpu: bool, budget_bytes: usize) !void {
        if (!training) {
            if (need_tokens <= self.eval_cap_tokens and
                self.eval_stream.len >= need_tokens * 3 * c.dim and
                self.eval_embeds.len >= need_tokens * c.dim and
                (budget_bytes == 0 or self.allocatedBytes() <= budget_bytes))
            {
                return;
            }
            var eval_tokens = if (budget_bytes > 0 and self.evalAllocatedBytes() > budget_bytes)
                need_tokens
            else
                @max(self.eval_cap_tokens, need_tokens);
            var eval_bytes = evalBytesFor(c, eval_tokens) catch return error.WindowExceedsMemoryBudget;
            if (budget_bytes > 0) {
                if (eval_bytes > budget_bytes) {
                    eval_tokens = need_tokens;
                    eval_bytes = evalBytesFor(c, eval_tokens) catch return error.WindowExceedsMemoryBudget;
                    if (eval_bytes > budget_bytes) return error.WindowExceedsMemoryBudget;
                }
                if (self.trainAllocatedBytes() +| eval_bytes > budget_bytes) {
                    self.freeTrain(a);
                }
            }
            const stream_len = eval_tokens * 3 * c.dim;
            const emb_len = eval_tokens * c.dim;
            // Free mismatched buffers before allocating replacements so peak live bytes never exceed budget.
            self.eval_cap_tokens = 0;
            if (self.eval_stream.len != stream_len and self.eval_stream.len > 0) {
                a.free(self.eval_stream);
                self.eval_stream = &.{};
            }
            if (self.eval_embeds.len != emb_len and self.eval_embeds.len > 0) {
                a.free(self.eval_embeds);
                self.eval_embeds = &.{};
            }
            if (self.eval_stream.len != stream_len) {
                self.eval_stream = try a.alloc(f32, stream_len);
                self.alloc_count += 1;
            }
            if (self.eval_embeds.len != emb_len) {
                self.eval_embeds = try a.alloc(f32, emb_len);
                self.alloc_count += 1;
            }
            self.eval_cap_tokens = eval_tokens;
            return;
        }

        const need_slots = layers.len + 1;
        const need_routed = has_gpu;
        if (need_tokens <= self.train_cap_tokens and
            self.slots.len >= need_slots and
            (!need_routed or self.has_routed) and
            self.dy.len >= need_tokens * 3 * c.dim and
            (budget_bytes == 0 or self.allocatedBytes() <= budget_bytes))
        {
            return;
        }
        const new_routed = self.has_routed or need_routed;
        var train_tokens = if (budget_bytes > 0 and self.trainAllocatedBytes() > budget_bytes)
            need_tokens
        else
            @max(self.train_cap_tokens, need_tokens);
        var effective_routed = new_routed;
        var train_bytes = trainBytesFor(layers, c, train_tokens, effective_routed) catch return error.WindowExceedsMemoryBudget;
        if (budget_bytes > 0) {
            if (train_bytes > budget_bytes) {
                train_tokens = need_tokens;
                effective_routed = need_routed;
                train_bytes = trainBytesFor(layers, c, train_tokens, effective_routed) catch return error.WindowExceedsMemoryBudget;
                if (train_bytes > budget_bytes) return error.WindowExceedsMemoryBudget;
            }
            if (self.evalAllocatedBytes() +| train_bytes > budget_bytes) {
                self.freeEval(a);
            }
        }
        const stream_len = train_tokens * 3 * c.dim;
        const r_len = train_tokens * c.moe.expert_latent_dim;
        const emb_len = train_tokens * c.dim;
        // Free mismatched buffers before allocating replacements so peak live bytes never exceed budget.
        self.train_cap_tokens = 0;
        for (self.slots) |*slot| {
            if (slot.stream.len != stream_len and slot.stream.len > 0) {
                a.free(slot.stream);
                slot.stream = &.{};
            }
            if ((!effective_routed or slot.routed_sum.len != r_len) and slot.routed_sum.len > 0) {
                a.free(slot.routed_sum);
                slot.routed_sum = &.{};
            }
        }
        if (self.embeds.len != emb_len and self.embeds.len > 0) {
            a.free(self.embeds);
            self.embeds = &.{};
        }
        if (self.dy.len != stream_len and self.dy.len > 0) {
            a.free(self.dy);
            self.dy = &.{};
        }
        if (self.slots.len < need_slots) {
            const slots = try a.alloc(CkptSlot, need_slots);
            @memset(slots, .{});
            @memcpy(slots[0..self.slots.len], self.slots);
            if (self.slots.len > 0) a.free(self.slots);
            self.slots = slots;
            self.alloc_count += 1;
        }
        for (self.slots[0..need_slots]) |*slot| {
            if (slot.stream.len != stream_len) {
                slot.stream = try a.alloc(f32, stream_len);
                self.alloc_count += 1;
            }
        }
        if (effective_routed) {
            for (layers, 0..) |l, i| {
                if (l.ffn != null and l.ffn.?.moe != null and self.slots[i].routed_sum.len != r_len) {
                    self.slots[i].routed_sum = try a.alloc(f32, r_len);
                    self.alloc_count += 1;
                }
            }
        }
        if (self.embeds.len != emb_len) {
            self.embeds = try a.alloc(f32, emb_len);
            self.alloc_count += 1;
        }
        if (self.dy.len != stream_len) {
            self.dy = try a.alloc(f32, stream_len);
            self.alloc_count += 1;
        }
        self.train_cap_tokens = train_tokens;
        self.has_routed = effective_routed;
    }
};

fn evictColdPages(raw: []const u8) void {
    const page = std.heap.page_size_min;
    const addr = @intFromPtr(raw.ptr);
    const start = std.mem.alignForward(usize, addr, page);
    const end = std.mem.alignBackward(usize, addr + raw.len, page);
    if (end <= start) return;
    const ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
    _ = std.posix.madvise(ptr, end - start, std.c.MADV.DONTNEED) catch {};
}

const Model = struct {
    a: A,
    arena: Arena,
    cpu_tmp: Arena,
    io: std.Io,
    src: wire.Source,
    mask: types.GroupMask,
    c: Config,
    plan: MemoryPlan = .{},
    prof: Prof = .{},
    ckpt: CkptPool = .{},
    last_gdp_recompute_allocs: usize = 0,
    files: std.AutoHashMapUnmanaged(std.Io.File.Handle, Mapping) = .empty,
    specs: std.ArrayList(types.ParamSpec) = .empty,
    weights: std.ArrayList(Weight) = .empty,
    layers: []Layer = undefined,
    keep: []f32 = undefined,
    embed: Linear = undefined,
    embed_scales: []f32 = &.{},
    head: Linear = undefined,
    head_scales: []f32 = &.{},
    readout: Weight = undefined,
    norm: Weight = undefined,
    sha: [32]u8 = undefined,
    ctx: ?metal.Ctx = null,
    layer: metal.UnifiedArena = undefined,
    scratch: metal.UnifiedArena = undefined,
    stream: m5.CmdStream = undefined,
    has_stream: bool = false,
    use_nax: bool = false,
    ops: tune.Ops = undefined,
    kernels: m5.Ops = undefined,
    fn alloc(m: *Model) A {
        return m.arena.allocator();
    }
    fn layerAllocator(m: *Model) A {
        if (m.ctx == null) {
            _ = m.cpu_tmp.reset(.retain_capacity);
            return m.cpu_tmp.allocator();
        }
        m.layer.reset();
        return m.layer.allocator();
    }
    fn bindSlice(m: *Model, src: anytype, copy: bool) !m5.GpuBuf {
        return m.stream.scratch.bindSlice(&m.layer, src, copy);
    }
    fn bindWeight(m: *Model, raw: []const u8) !m5.GpuBuf {
        if (!m.plan.streaming_codes and raw.len > 0) {
            const addr = @intFromPtr(raw.ptr);
            var it = m.files.valueIterator();
            while (it.next()) |v| {
                const buf = v.mtl orelse continue;
                const base = @intFromPtr(v.data.ptr);
                if (addr >= base and addr - base + raw.len <= v.data.len) {
                    const off = addr - base;
                    if (off % 4 == 0) {
                        return .{ .mtl_buf = buf, .offset = off, .len_bytes = raw.len };
                    }
                    break;
                }
            }
        }
        return m.stream.scratch.upload(raw);
    }
    fn syncGpu(m: *Model) !void {
        if (m.has_stream) try m.stream.sync();
    }
    fn destroy(m: *Model) void {
        m.ckpt.deinit(m.a);
        if (m.has_stream) {
            m.stream.deinit();
            m.has_stream = false;
        }
        if (m.ctx) |*ctx| {
            var it_mtl = m.files.valueIterator();
            while (it_mtl.next()) |v| {
                if (v.mtl) |buf| {
                    const mapped: []align(std.heap.page_size_min) u8 = @constCast(v.data);
                    v.mtl = null;
                    v.data = &.{};
                    ctx.releaseMapped(buf, 0, mapped);
                }
            }
            m.scratch.deinit();
            m.layer.deinit();
            ctx.deinit();
        }
        var it = m.files.valueIterator();
        while (it.next()) |v| if (v.data.len > 0) std.posix.munmap(v.data);
        m.src.close();
        m.cpu_tmp.deinit();
        m.arena.deinit();
        m.a.destroy(m);
    }
    fn tensor(m: *Model, key: Bytes, dt: Bytes, shape: ?[]const usize) !Tensor {
        const e = m.src.entries.get(key) orelse return error.MissingWeight;
        if (shape) |s| if (!std.mem.eql(usize, s, e.desc.shape)) return error.ShapeMismatch;
        if (!eq(dt, e.desc.dtype) and !(eq(dt, "wide") and (eq(e.desc.dtype, "BF16") or eq(e.desc.dtype, "F32")))) return error.DtypeMismatch;
        const file = m.files.get(e.file.handle).?;
        return .{ .name = key, .dt = e.desc.dtype, .shape = e.desc.shape, .raw = file.data[e.pos..][0..try e.desc.size()] };
    }
    fn spec(m: *Model, l: usize, key: Bytes, group: types.ParamGroup, kind: types.ParamKind, shape: []const usize) !usize {
        var s = types.ParamSpec{
            .unit_idx = @intCast(l),
            .key = key,
            .tensor_name = key,
            .group = group,
            .kind = kind,
            .ndim = @intCast(shape.len),
            .numel = 1,
        };
        @memcpy(s.shape[0..shape.len], shape);
        for (shape) |d| s.numel *= d;
        try m.specs.append(m.alloc(), s);
        return m.specs.items.len - 1;
    }
};

const Reader = struct {
    m: *Model,
    l: usize,
    p: Bytes,
    fn name(r: Reader, s: Bytes) !Bytes {
        return std.mem.concat(r.m.alloc(), u8, &.{ r.p, s });
    }
    fn weight(r: Reader, s: Bytes, dt: Bytes, shape: []const usize, group: ?types.ParamGroup) !Weight {
        return r.bind(s, dt, shape, group, null, null);
    }
    fn bind(r: Reader, s: Bytes, dt: Bytes, shape: []const usize, group: ?types.ParamGroup, first: ?usize, scalar: ?usize) !Weight {
        const m = r.m;
        const t = try m.tensor(try r.name(s), dt, shape);
        var w = Weight{ .tensor = t, .first = first, .scalar = scalar, .add = group == .router or group == .hc };
        if (group) |g| if (m.mask.includes(g)) {
            const kind: types.ParamKind = if (w.add) if (eq(t.dt, "BF16")) .add_bf16_router else .add_f32_router else if (eq(t.dt, "BF16")) .rel_bf16_norm else if (eq(t.dt, "F16")) .rel_f16_scale else .rel_f32;
            w.idx = try m.spec(r.l, t.name, g, kind, shape);
        };
        if (w.idx != null or scalar != null) {
            try m.weights.append(m.alloc(), w);
            m.files.getPtr(m.src.entries.get(t.name).?.file.handle).?.tuned = true;
        }
        return w;
    }
    fn lin(r: Reader, comptime s: Bytes, n: usize, k: usize) !Linear {
        if (k % 128 != 0) return error.InvalidGeometry;
        return .{
            .codes = try r.m.tensor(try r.name(s ++ ".weight"), "I32", &.{ n, m5.Fast6.wordsForK(k) }),
            .sc = try r.weight(s ++ ".scales", "F32", &.{ 1, n }, if (r.p.len == 0) null else .banks),
            .k = k,
            .n = n,
        };
    }
    fn norm(r: Reader, comptime s: Bytes, n: usize) !Weight {
        return r.weight(s ++ ".weight", "BF16", &.{n}, .norms);
    }
    fn hc(r: Reader, s: Bytes, n: usize) !Weight {
        return r.weight(s, "wide", &.{n}, .hc);
    }
    fn conn(r: Reader, comptime s: Bytes) !Conn {
        return .{
            .read = try r.hc(s ++ "_connection.reader.read_logit", 3),
            .write = try r.hc(s ++ "_connection.writer.write_logit", 3),
            .ret = try r.hc(s ++ "_connection.writer.discount.retention_logit", 3),
            .norm = try r.norm(s ++ "_norm", r.m.c.dim),
        };
    }
    fn mlp(r: Reader, comptime s: Bytes, h: usize) !Mlp {
        const d = r.m.c.dim;
        return .{ .up = try r.lin(s ++ ".w1", h, d), .down = try r.lin(s ++ ".w2", d, h) };
    }
    fn pair(r: Reader, comptime s: Bytes, n: usize, k: usize, rate: usize, start: usize, count: usize, scalar: ?usize) !Pair {
        if (rate < 24 or rate > 64 or rate % 2 != 0) return error.InvalidRate;
        const first = r.l * r.m.c.moe.num_experts + start;
        return .{
            .codes = try r.m.tensor(try r.name(s ++ ".trellis_pm"), "U16", &.{ count, n / 32, k / 16, 2, rate }),
            .u = try r.bind(s ++ ".suh", "F16", &.{ count, k }, .experts, first, null),
            .v = try r.bind(s ++ ".svh", "F16", &.{ count, n }, .experts, first, scalar),
        };
    }
    fn moe(r: Reader) !Moe {
        const m = r.m;
        const c = m.c.moe;
        const d = m.c.dim;
        const e = c.num_experts;
        const z = c.expert_latent_dim;
        const meta = try m.tensor(try r.name("experts.pair1_meta"), "U32", null);
        if (meta.shape.len != 2 or meta.shape[0] > e or (meta.shape[1] != 3 and meta.shape[1] != 4) or z % 128 != 0) return error.InvalidMetadata;
        const groups = try m.alloc().alloc(Group, meta.shape[0]);
        const data = std.mem.bytesAsSlice(u32, meta.raw);
        var start: usize = 0;
        for (groups, 0..) |*g, i| {
            const meta_row = data[i * meta.shape[1] ..][0..meta.shape[1]];
            const count = meta_row[0];
            const h = meta_row[1];
            if (count == 0 or count > e - start or h == 0 or h % 128 != 0 or h > std.mem.alignForward(usize, c.expert_hidden_dim, 128)) return error.InvalidMetadata;
            const gr = Reader{ .m = m, .l = r.l, .p = try fmt(m.alloc(), "{s}experts.g{d}.", .{ r.p, i }) };
            const scalar = if (m.mask.group_scales) try m.spec(r.l, try gr.name("scale"), .group_scales, .abs_f32_group_scale, &.{1}) else null;
            g.* = .{
                .start = start,
                .count = count,
                .up = try gr.pair("w1", h, z, meta_row[2], start, count, scalar),
                .down = try gr.pair("w2", z, h, meta_row[meta_row.len - 1], start, count, scalar),
            };
            start += count;
        }
        if (start != e) return error.InvalidMetadata;
        return .{
            .reader = try r.hc("shortcut_moe_reader.read_logit", 3),
            .pre = try r.norm("shortcut_moe_pre_norm", d),
            .gate = try r.weight("gate.weight", "BF16", &.{ e, d }, .router),
            .bias = try r.weight("router_biases", "F32", &.{e}, .router),
            .down = try r.lin("routed_expert_down_proj", z, d),
            .up = try r.lin("routed_expert_up_proj", d, z),
            .norm = try r.norm("routed_expert_norm", z),
            .groups = groups,
        };
    }
    fn layer(r: Reader, is_gdp: bool) !Layer {
        const c = r.m.c;
        const d = c.dim;
        const g = c.gdp;
        const h = g.n_v_heads;
        const q = if (is_gdp) h * g.qk_head_dim else c.n_heads * c.head_dim;
        const k = if (is_gdp) q * g.num_householder else c.head_dim;
        const v = if (is_gdp) h * g.v_head_dim * g.num_householder else c.head_dim;
        const o = if (is_gdp) h * g.v_head_dim else q;
        var l = Layer{
            .conn = try r.conn("attention"),
            .q = try r.lin("attention.wq", q, d),
            .k = try r.lin("attention.wk", k, d),
            .v = try r.lin("attention.wv", v, d),
            .o = try r.lin("attention.wo", d, o),
            .mixer = undefined,
        };
        if (is_gdp) {
            var conv: [3]Tensor = undefined;
            var conv_f32: [3][]f32 = undefined;
            for ([_]Bytes{
                "attention.q_conv1d.weight",
                "attention.k_conv1d.weight",
                "attention.v_conv1d.weight",
            }, [_]usize{ q, k, v }, &conv, &conv_f32) |s, n, *t, *cf| {
                t.* = try r.m.tensor(try r.name(s), "BF16", &.{
                    n,
                    g.conv_kernel_size,
                });
                const buf = try r.m.alloc().alloc(f32, t.raw.len / 2);
                for (buf, 0..) |*dst, idx| dst.* = t.at(idx);
                cf.* = buf;
            }
            l.mixer = .{
                .gdp = .{
                    .conv = conv,
                    .conv_f32 = conv_f32,
                    .gate = try r.lin("attention.wo_gate", o, d),
                    .decay = try r.lin("attention.w_decay", h, d),
                    .beta = try r.lin("attention.w_beta", h * g.num_householder, d),
                    .a = try r.hc("attention.decay.A_log", h),
                    .bias = try r.hc("attention.decay.dt_bias", h),
                    .norm = try r.norm("attention.o_norm", o),
                },
            };
        } else {
            const j = c.dsa;
            const b = "attention.indexer.";
            l.mixer = .{
                .dsa = .{
                    .q = try r.lin(b ++ "wq_b", j.n_heads * j.head_dim, d),
                    .k = try r.weight(b ++ "wk.weight", "BF16", &.{ j.head_dim, d }, null),
                    .w = try r.weight(b ++ "weights_proj.weight", "BF16", &.{ j.n_heads, d }, null),
                    .qn = try r.weight(b ++ "q_input_norm.weight", "BF16", &.{d}, null),
                    .qb = try r.weight(b ++ "q_input_norm.bias", "BF16", &.{d}, null),
                    .kn = try r.weight(b ++ "k_norm.weight", "BF16", &.{j.head_dim}, null),
                    .kb = try r.weight(b ++ "k_norm.bias", "BF16", &.{j.head_dim}, null),
                },
            };
        }
        return l;
    }
};

pub fn open(a: A, io: std.Io, cfg: *const types.TuneConfig) !types.ArchAdapter {
    var dir = try std.Io.Dir.cwd().openDir(io, cfg.pack_dir, .{});
    defer dir.close(io);
    const m = try a.create(Model);
    m.* = .{ .a = a, .io = io, .arena = Arena.init(a), .cpu_tmp = Arena.init(a), .mask = cfg.groups, .src = .{ .io = io }, .c = undefined };
    errdefer m.destroy();
    const al = m.alloc();
    m.c = try wire.jsonFile(Config, al, io, dir, "params.json");
    const c = m.c;
    try c.check();
    m.src = try wire.Source.open(al, io, dir);
    for (m.src.files.values()) |f| {
        try m.files.ensureUnusedCapacity(al, 1);
        const view = try std.posix.mmap(null, try f.length(io), .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
        m.files.putAssumeCapacity(f.handle, .{ .data = view });
    }
    if (cfg.trunk_lr == 0) m.mask.banks = false;
    var layers: std.ArrayList(Layer) = .empty;
    const pattern = c.hybrid_layer_pattern;
    var i: usize = 0;
    while (i < pattern.len) {
        const ch = pattern[i];
        if (ch != 'M' and ch != '*') return error.InvalidHybridPattern;
        var r = Reader{ .m = m, .l = layers.items.len, .p = try fmt(al, "layers.{d}.", .{i}) };
        var layer = try r.layer(ch == 'M');
        i += 1;
        if (i < pattern.len and (pattern[i] == '-' or pattern[i] == 'E')) {
            const routed = pattern[i] == 'E';
            // Dense FFNs own a sublayer. Shortcut MoE weights live on the mixer.
            if (!routed) r.p = try fmt(al, "layers.{d}.", .{i});
            layer.ffn = .{
                .conn = try r.conn("ffn"),
                .mlp = if (routed) try r.mlp("shared_experts", c.moe.num_shared_experts * c.moe.expert_hidden_dim) else try r.mlp("ffn.ffn", c.hidden_dim),
                .moe = if (routed) try r.moe() else null,
            };
            i += 1;
        }
        try layers.append(al, layer);
    }
    m.layers = layers.items;
    m.keep = try al.alloc(f32, m.layers.len * c.moe.num_experts);
    @memset(m.keep, 1);
    const r = Reader{ .m = m, .l = m.layers.len, .p = "" };
    m.embed = try r.lin("tok_embeddings", c.vocab_size, c.dim);
    m.embed_scales = try frozenScales(al, m.embed);
    m.head = try r.lin("output", c.vocab_size, c.dim);
    m.head_scales = try frozenScales(al, m.head);
    m.norm = try r.norm("norm", c.dim);
    m.readout = try r.hc("wide_residual_readout.read_logit", 3);
    var pack_code_bytes: usize = 0;
    for (m.layers) |l| if (l.ffn) |f| if (f.moe) |moe| for (moe.groups) |g| {
        pack_code_bytes += g.up.codes.raw.len + g.down.codes.raw.len;
    };
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(m.head.codes.raw);
    hash.update(m.head.sc.tensor.raw);
    hash.final(&m.sha);
    const executing = cfg.mode != .write and cfg.mode != .preflight;
    const cpu = cfg.force_cpu or !executing;
    const working_set: usize = if (!cpu) host.metal.Device.recommendedMaxWorkingSetSize() else 0;
    m.plan = try MemoryPlan.init(c, cfg.resident_codes_gb, working_set, pack_code_bytes, executing);
    if (!cpu) {
        m.ctx = try metal.Ctx.init(a);
        const slab: usize = if (c.dim >= 4096) 128 << 20 else 64 << 20;
        m.layer = metal.UnifiedArena.init(&m.ctx.?, slab);
        m.scratch = metal.UnifiedArena.init(&m.ctx.?, slab);
        m.stream = m5.CmdStream.init(&m.ctx.?, slab);
        m.has_stream = true;
        try m5.ensurePipelines(&m.stream);
        if (nax.available(&m.ctx.?)) {
            if (nax.ensureCompiled(&m.ctx.?)) {
                m.use_nax = true;
            } else |_| {}
        }
        if (!m.plan.streaming_codes) {
            const page = std.heap.pageSize();
            var it_map = m.files.valueIterator();
            while (it_map.next()) |v| {
                const aligned_len = std.mem.alignForward(usize, v.data.len, page);
                v.mtl = m.ctx.?.dev.wrap(@constCast(v.data.ptr), aligned_len) catch null;
            }
        }
    }
    const ctx = if (m.ctx) |*context| context else null;
    m.ops = try tune.Ops.init(a, ctx);
    m.kernels = .{ .allocator = a, .force_cpu = cpu, .ctx = ctx };
    if (!cpu) {
        m.ops.registerArena(&m.layer);
        m.kernels.layer = &m.layer;
        m.kernels.scratch = &m.scratch;
    }
    return .{ .ptr = m, .vtable = &vtable };
}

fn model(ptr: *anyopaque) *Model {
    return @ptrCast(@alignCast(ptr));
}

fn deinit(ptr: *anyopaque) void {
    model(ptr).ops.deinit();
    model(ptr).destroy();
}

fn hiddenDim(ptr: *anyopaque) usize {
    return model(ptr).c.dim;
}

fn numLayers(ptr: *anyopaque) usize {
    return model(ptr).layers.len;
}

fn numExperts(ptr: *anyopaque) usize {
    return model(ptr).c.moe.num_experts;
}

fn numUnits(ptr: *anyopaque) usize {
    return numLayers(ptr) + 1;
}

fn paramSpecs(ptr: *anyopaque) []const types.ParamSpec {
    return model(ptr).specs.items;
}

fn teacherHeadSha256(ptr: *anyopaque) [32]u8 {
    return model(ptr).sha;
}

fn initParams(ptr: *anyopaque, a: A) ![]Buf {
    const specs = paramSpecs(ptr);
    const p = try a.alloc(Buf, specs.len);
    var n: usize = 0;
    errdefer {
        for (p[0..n]) |v| a.free(v.data);
        a.free(p);
    }
    for (p, specs) |*v, s| {
        v.data = try a.alloc(f32, s.numel);
        @memset(v.data, if (s.kind == .abs_f32_group_scale) 1 else 0);
        n += 1;
    }
    return p;
}

fn setCoverageWeights(ptr: *anyopaque, weights: []const f32) !void {
    const m = model(ptr);
    if (weights.len != m.keep.len) return error.ShapeMismatch;
    for (weights) |v| if (!(v >= 0 and v <= 1)) return error.InvalidCoverage;
    @memcpy(m.keep, weights);
}

fn evaluate(m: *Model, p: []const Buf, plan: types.PlanRef, idx: []const usize, chunk: usize, counts: ?[]u64, result: *types.EvalResult) !void {
    var batch = if (plan.loadBatchRagged) |load_ragged|
        try load_ragged(plan.ptr, m.a, idx)
    else
        try plan.loadBatch(plan.ptr, m.a, idx);
    defer batch.deinit(m.a);
    const step = try runBatch(m, p, batch.view, chunk, 0, null, counts);
    result.kl_sum += step.mean_kl * @as(f64, @floatFromInt(step.n_tokens));
    result.n_tokens += step.n_tokens;
}

fn coveragePass(ptr: *anyopaque, plan: types.PlanRef, idx: []const usize, limit: usize, chunk: usize) !types.CoverageResult {
    const m = model(ptr);
    const p = try initParams(ptr, m.a);
    defer types.freeParamBufs(m.a, p);
    const counts = try m.a.alloc(u64, m.keep.len);
    errdefer m.a.free(counts);
    @memset(counts, 0);
    var result = types.EvalResult{ .kl_sum = 0, .n_tokens = 0 };
    const allow_ragged = plan.loadBatchRagged != null;
    var i: usize = 0;
    while (i < idx.len) {
        if (idx[i] >= plan.windowCount(plan.ptr)) return error.InvalidWindow;
        const n = plan.windowTokens(plan.ptr, idx[i]);
        if (n == 0) return error.InvalidWindow;
        var end = i + 1;
        if (allow_ragged) {
            var tok_sum: usize = n;
            while (end < idx.len and idx[end] < plan.windowCount(plan.ptr)) {
                const next_n = plan.windowTokens(plan.ptr, idx[end]);
                if (next_n == 0 or tok_sum +| next_n > limit) break;
                tok_sum += next_n;
                end += 1;
            }
        } else {
            while (end < idx.len and end - i < limit / n and idx[end] < plan.windowCount(plan.ptr) and plan.windowTokens(plan.ptr, idx[end]) == n) end += 1;
        }
        try evaluate(m, p, plan, idx[i..end], chunk, counts, &result);
        i = end;
    }
    return .{
        .counts = counts,
        .n_layers = m.layers.len,
        .n_experts = m.c.moe.num_experts,
        .train_kl = result.mean(),
        .tokens_evaluated = result.n_tokens,
    };
}

fn evalLoss(ptr: *anyopaque, p: []const Buf, plan: types.PlanRef, batches: []const []const usize, chunk: usize) !types.EvalResult {
    var result = types.EvalResult{ .kl_sum = 0, .n_tokens = 0 };
    for (batches) |idx| try evaluate(model(ptr), p, plan, idx, chunk, null, &result);
    return result;
}

fn forwardLossAndGrads(ptr: *anyopaque, p: []const Buf, batch: types.BatchView, chunk: usize, target: f32, g: []Buf) !types.GradStepResult {
    return runBatch(model(ptr), p, batch, chunk, target, g, null);
}

fn preflight(ptr: *anyopaque, _: A, plan: types.PlanRef, val: usize) !types.PreflightInfo {
    const m = model(ptr);
    const n = plan.windowCount(plan.ptr);
    if (n <= val) return error.InvalidSplit;
    for (0..n) |i| if (plan.windowTokens(plan.ptr, i) == 0) return error.InvalidWindow;
    var bytes: u64 = 0;
    var it = m.files.valueIterator();
    while (it.next()) |s| if (s.tuned) {
        bytes += s.data.len;
    };
    return .{ .n_layers = m.layers.len, .hidden_dim = m.c.dim, .tuned_tensors_in_pack = m.weights.items.len, .shards_rewritten_bytes = bytes };
}

fn initParamsInto(ptr: *anyopaque, out: []Buf) !void {
    const specs = paramSpecs(ptr);
    if (out.len != specs.len) return error.ShapeMismatch;
    for (out, specs) |v, s| {
        if (v.data.len != s.numel) return error.ShapeMismatch;
        @memset(v.data, if (s.kind == .abs_f32_group_scale) 1 else 0);
    }
}

fn gpuOps(ptr: *anyopaque) ?*anyopaque {
    const m = model(ptr);
    return if (m.ctx != null) &m.ops else null;
}

const vtable = types.ArchVTable{
    .deinit = deinit,
    .hiddenDim = hiddenDim,
    .numLayers = numLayers,
    .numExperts = numExperts,
    .numUnits = numUnits,
    .paramSpecs = paramSpecs,
    .initParams = initParams,
    .setCoverageWeights = setCoverageWeights,
    .coveragePass = coveragePass,
    .evalLoss = evalLoss,
    .forwardLossAndGrads = forwardLossAndGrads,
    .buildStoredPatches = buildStoredPatches,
    .preflight = preflight,
    .teacherHeadSha256 = teacherHeadSha256,
    .gpuOps = gpuOps,
    .initParamsInto = initParamsInto,
    .supports_ragged_batches = true,
};

fn validate(m: *Model, p: []const Buf) !void {
    if (p.len != m.specs.items.len) return error.ShapeMismatch;
    for (p, m.specs.items) |v, s| if (v.data.len != s.numel) return error.ShapeMismatch;
}
const V = struct {
    x: []f32 = &.{},
    g: []f32 = &.{},
    fn sub(v: V, start: usize, n: usize) V {
        return .{ .x = v.x[start..][0..n], .g = if (v.g.len == 0) &.{} else v.g[start..][0..n] };
    }
    fn row(v: V, i: usize, d: usize) V {
        return v.sub(i * d, d);
    }
    fn make(a: A, n: usize, grad: bool) !V {
        return .{ .x = try zeros(a, n), .g = if (grad) try zeros(a, n) else &.{} };
    }
};

fn axpy(y: []f32, x: []const f32, s: f32) void {
    for (y, x) |*v, u| v.* += u * s;
}

fn dot(x: []const f32, y: []const f32) f32 {
    var sum: f32 = 0;
    for (x, y) |v, u| sum += v * u;
    return sum;
}

fn scale(x: []f32, s: f32) void {
    for (x) |*v| v.* *= s;
}

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

// Each replay owns one short-lived tape.
const Pull = struct { ctx: *anyopaque, run: *const fn (*anyopaque, *Tape) anyerror!void };
const Tape = struct {
    a: A,
    m: *Model,
    p: []const Buf,
    grads: ?[]Buf = null,
    divisor: f64 = 1,
    routed_sum: ?[]f32 = null,
    win_lens: []const usize = &.{},
    pulls: std.ArrayList(Pull) = .empty,
    leaves: std.ArrayList(Leaf) = .empty,
    temp_grad: []f32 = &.{},
    gdp_state_scratch: []f32 = &.{},
    gdp_state_allocs: usize = 0,
    fn gdpStateScratch(t: *Tape, n: usize) ![]f32 {
        if (t.gdp_state_scratch.len < n) {
            t.gdp_state_scratch = try t.a.alloc(f32, n);
            t.gdp_state_allocs += 1;
        }
        return t.gdp_state_scratch[0..n];
    }
    fn tempGrad(t: *Tape, n: usize) ![]f32 {
        if (t.m.ctx == null) return t.m.a.alloc(f32, n);
        if (t.temp_grad.len < n) t.temp_grad = try t.a.alloc(f32, n);
        return t.temp_grad[0..n];
    }
    fn record(t: *Tape, op: anytype) !void {
        if (t.grads == null) return;
        const T = @TypeOf(op);
        const ctx = try t.a.create(T);
        ctx.* = op;
        try t.pulls.append(t.a, .{ .ctx = ctx, .run = struct {
            fn run(ptr: *anyopaque, tape: *Tape) !void {
                const data: *T = @ptrCast(@alignCast(ptr));
                try data.back(tape);
            }
        }.run });
    }
    fn reverse(t: *Tape) !void {
        while (t.pulls.pop()) |p| try p.run(p.ctx, t);
        try t.m.syncGpu();
        for (t.leaves.items) |leaf| Backend.accumulateLeafGrad(leaf, t);
    }
};

fn buildStoredPatches(ptr: *anyopaque, a: A, p: []const Buf) ![]types.OwnedPatch {
    const m = model(ptr);
    try validate(m, p);
    for (p) |param| for (param.data) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteParameter;
    };
    const out = try a.alloc(types.OwnedPatch, m.weights.items.len);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |*patch| patch.deinit(a);
        a.free(out);
    }
    for (m.weights.items, out) |w, *patch| {
        const t = w.tensor;
        const bytes = try a.alloc(u8, t.raw.len);
        errdefer a.free(bytes);
        for (0..w.count()) |i| {
            const x = w.value(m, p, i);
            if (!std.math.isFinite(x)) return error.NonFiniteParameter;
            if (w.first != null) try tune.Ops.checkFold(&.{t.at(i)}, &.{x});
            store(bytes, t.dt, i, x);
        }
        patch.* = .{
            .tensor_name = try a.dupe(u8, t.name),
            .bytes = bytes,
            .dtype = if (eq(t.dt, "F16")) "F16" else if (eq(t.dt, "BF16")) "BF16" else "F32",
            .ndim = @intCast(t.shape.len),
            .shape = @splat(0),
        };
        @memcpy(patch.shape[0..t.shape.len], t.shape);
        done += 1;
    }
    return out;
}

// Operations with a shared CPU/Metal implementation use the synchronous Ops context.
fn make(t: *Tape, n: usize) !V {
    // Metal producers overwrite their output. The routed sum is the exception.
    if (t.m.ctx != null) return .{ .x = try t.a.alloc(f32, n), .g = if (t.grads != null) try zeros(t.a, n) else &.{} };
    return V.make(t.a, n, t.grads != null);
}

/// Clean integration seam for fused NAX (`tune_m5_nax`) and GPU-resident tape (`tune_m5_ops`).
const Backend = struct {
    fn fast6LinearFwd(m: *Model, w: m5.Fast6, x: []const f32, y: []f32) !void {
        if (m.ctx != null) {
            const rows = x.len / w.dim;
            const x_buf = try m.bindSlice(x, true);
            const y_buf = try m.bindSlice(y, false);
            const w_buf = try m.bindWeight(std.mem.sliceAsBytes(w.words));
            const sc_buf = try m.bindSlice(w.scales, true);
            if (m.use_nax) {
                const spec = try nax.Fast6Spec.init(w.dim, w.scales.len);
                const scratch_x = try m.stream.scratch.allocBytes(nax.fast6FwdScratchBytes(rows, w.dim));
                const pass = m.stream.beginCmd();
                try nax.fast6Fwd(&m.ctx.?, pass.*, spec, rows, x_buf.bound(), w_buf.bound(), sc_buf.bound(), y_buf.bound(), scratch_x.bound(), false);
                m.stream.recordDispatch();
                try m5.roundBf16Gpu(&m.stream, y_buf, y.len);
            } else {
                try m5.fast6G1LinearFwdGpu(&m.stream, .{ .words = w_buf, .scales = sc_buf, .dim = w.dim, .out_dim = w.scales.len }, x_buf, y_buf, rows, true);
            }
            return;
        }
        try m.kernels.fast6G1LinearFwd(w, x, y);
        try m.ops.roundBf16(y);
    }

    fn fast6LinearBwd(m: *Model, w: m5.Fast6, x: []const f32, dy: []const f32, dx: []f32, ds: ?[]f32) !void {
        if (m.ctx != null) {
            const rows = x.len / w.dim;
            const x_buf = try m.bindSlice(x, true);
            const dy_buf = try m.bindSlice(dy, true);
            const dx_buf = try m.bindSlice(dx, true);
            const w_buf = try m.bindWeight(std.mem.sliceAsBytes(w.words));
            const sc_buf = try m.bindSlice(w.scales, true);
            if (m.use_nax) {
                const spec = try nax.Fast6Spec.init(w.dim, w.scales.len);
                const pass = m.stream.beginCmd();
                if (ds) |ds_slice| {
                    const ds_buf = try m.bindSlice(ds_slice, true);
                    const scratch_x = try m.stream.scratch.allocBytes(nax.fast6FwdScratchBytes(rows, w.dim));
                    try nax.fast6BwdScales(&m.ctx.?, pass.*, spec, rows, x_buf.bound(), dy_buf.bound(), w_buf.bound(), ds_buf.bound(), scratch_x.bound(), true);
                    m.stream.recordDispatch();
                }
                const sc_bwd = nax.fast6BwdXScratchBytes(rows, w.dim, w.scales.len);
                const scratch_dy = try m.stream.scratch.allocBytes(sc_bwd.dy_bf16_bytes);
                const scratch_dx = try m.stream.scratch.allocBytes(sc_bwd.dx_rot_f32_bytes);
                try nax.fast6BwdX(&m.ctx.?, pass.*, spec, rows, dy_buf.bound(), w_buf.bound(), sc_buf.bound(), dx_buf.bound(), scratch_dy.bound(), scratch_dx.bound(), true);
                m.stream.recordDispatch();
            } else {
                const ds_buf: ?m5.GpuBuf = if (ds) |ds_slice| try m.bindSlice(ds_slice, true) else null;
                try m5.fast6G1LinearBwdGpu(&m.stream, .{ .words = w_buf, .scales = sc_buf, .dim = w.dim, .out_dim = w.scales.len }, x_buf, dy_buf, dx_buf, ds_buf, rows, true);
            }
            return;
        }
        try m.kernels.fast6G1LinearBwd(w, x, dy, dx, ds);
    }

    fn chunkedKlHead(m: *Model, w: m5.Fast6, student: []const f32, ref: []const f32, chunk: usize, dx: ?[]f32) !f64 {
        if (m.ctx != null) {
            const rows = student.len / w.dim;
            const vocab = w.scales.len;
            const h_buf = try m.bindSlice(student, true);
            const ref_buf = try m.bindSlice(ref, true);
            const dx_buf: ?m5.GpuBuf = if (dx) |g| try m.bindSlice(g, false) else null;
            const w_buf = try m.bindWeight(std.mem.sliceAsBytes(w.words));
            const sc_buf = try m.bindSlice(w.scales, true);
            const losses_buf = try m.stream.scratch.alloc(f32, rows);
            // Keep the frozen KL head in exact FP32 (`fast6G1ChunkedKlGpu`) so softmax
            // subtraction `(p_student - p_teacher)` never amplifies BF16 rounding noise.
            try m5.fast6G1ChunkedKlGpu(&m.stream, .{ .words = w_buf, .scales = sc_buf, .dim = w.dim, .out_dim = vocab }, h_buf, ref_buf, rows, chunk, dx_buf, losses_buf);
            defer m.stream.resetScratch();
            try m.stream.waitInflight();
            return m5.sumLossesF64(losses_buf, rows);
        }
        const loss = try m.kernels.fast6G1ChunkedKlFwdBwd(w, student, ref, chunk, dx orelse &.{});
        return loss.kl_sum;
    }

    fn routedExperts(m: *Model, jobs: []const m5.Routed, x: []const f32, y: []f32, dy: []const f32, dx: []f32) !void {
        try m5.routedGpu(m.kernels, jobs, x, y, dy, dx);
    }

    fn accumulateLeafGrad(o: Leaf, t: *Tape) void {
        const ts = t.m.prof.start(t.m.io);
        defer t.m.prof.stop(t.m.io, ts, &t.m.prof.grad_accum);
        const w = o.w;
        const g = t.grads.?;
        // Unscale before accumulation because each super-batch chunk has its own cotangent history.
        const s = if (w.scalar) |j| t.p[j].data[0] else 1;
        for (o.y.g, o.start..) |dy, i| {
            const z: f32 = @floatCast(@as(f64, if (w.add) dy else dy * w.tensor.at(i) * w.keep(t.m, i)) / t.divisor);
            if (w.idx) |j| g[j].data[i] += z * s;
            if (w.scalar) |j| g[j].data[0] += z * (1 + if (w.idx) |k| t.p[k].data[i] else 0);
        }
    }
};

const Leaf = struct {
    w: Weight,
    y: V,
    start: usize,
};

fn slice(t: *Tape, w: Weight, start: usize, n: usize) !V {
    const y = try make(t, n);
    for (y.x, start..) |*v, i| v.* = w.value(t.m, t.p, i);
    if (t.grads != null and (w.idx != null or w.scalar != null)) {
        try t.leaves.append(t.a, Leaf{ .w = w, .y = y, .start = start });
    }
    return y;
}

fn read(t: *Tape, w: Weight) !V {
    return slice(t, w, 0, w.count());
}

fn row(x: []f32, i: usize, d: usize) []f32 {
    return x[i * d ..][0..d];
}

fn fast(w: Linear, scales: []const f32) m5.Fast6 {
    return .{ .words = std.mem.bytesAsSlice(i32, w.codes.raw), .scales = scales, .dim = w.k };
}

fn frozenScales(a: A, w: Linear) ![]f32 {
    const scales = try a.alloc(f32, w.n);
    for (scales, 0..) |*v, i| v.* = w.sc.tensor.at(i);
    return scales;
}

fn gather(ops: m5.Ops, w: m5.Fast6, ids: []const u32, y: []f32) !void {
    for (ids) |id| if (id >= w.scales.len) return error.InvalidToken;
    try ops.fast6G1EmbedFwd(w, ids, y, true);
}

const Dense = struct {
    x: V,
    y: V,
    w: m5.Fast6,
    ds: ?[]f32,
    fn back(o: Dense, t: *Tape) !void {
        if (t.m.ctx != null) {
            try Backend.fast6LinearBwd(t.m, o.w, o.x.x, o.y.g, o.x.g, o.ds);
            return;
        }
        // Several projections share each normalized input. Ops overwrites dx.
        const dx = try t.tempGrad(o.x.x.len);
        defer t.m.a.free(dx);
        try Backend.fast6LinearBwd(t.m, o.w, o.x.x, o.y.g, dx, o.ds);
        axpy(o.x.g, dx, 1);
    }
};

fn linear(t: *Tape, x: V, w: Linear) !V {
    const sc = try read(t, w.sc);
    const y = try make(t, x.x.len / w.k * w.n);
    const op = Dense{ .x = x, .y = y, .w = fast(w, sc.x), .ds = if (w.sc.idx != null) sc.g else null };
    try Backend.fast6LinearFwd(t.m, op.w, x.x, y.x);
    try t.record(op);
    return y;
}

const Mat = struct {
    x: V,
    y: V,
    w: V,
    fn back(o: Mat, t: *Tape) !void {
        const n = o.x.x.len / t.m.c.dim;
        const d = o.x.x.len / n;
        const h = o.y.x.len / n;
        if (t.m.ctx != null) {
            const dy_b = try t.m.bindSlice(o.y.g, true);
            const w_b = try t.m.bindSlice(o.w.x, true);
            const dx_b = try t.m.bindSlice(o.x.g, true);
            const x_b = try t.m.bindSlice(o.x.x, true);
            const dw_b = try t.m.bindSlice(o.w.g, true);
            try m5.gemmF32Gpu(&t.m.stream, dy_b, w_b, dx_b, n, d, h, false, false, true);
            try m5.gemmF32Gpu(&t.m.stream, dy_b, x_b, dw_b, h, d, n, true, false, true);
            return;
        }
        try t.m.ops.gemmF32(o.y.g, o.w.x, o.x.g, n, d, h, false, false, true);
        try t.m.ops.gemmF32(o.y.g, o.x.x, o.w.g, h, d, n, true, false, true);
    }
};

fn exact(t: *Tape, x: V, w: Weight) !V {
    const weight = try read(t, w);
    const n = x.x.len / w.tensor.shape[1];
    const y = try make(t, n * w.tensor.shape[0]);
    if (t.m.ctx != null) {
        const x_b = try t.m.bindSlice(x.x, true);
        const w_b = try t.m.bindSlice(weight.x, true);
        const y_b = try t.m.bindSlice(y.x, false);
        try m5.gemmF32Gpu(&t.m.stream, x_b, w_b, y_b, n, w.tensor.shape[0], w.tensor.shape[1], false, true, false);
    } else {
        try t.m.ops.gemmF32(x.x, weight.x, y.x, n, w.tensor.shape[0], w.tensor.shape[1], false, true, false);
    }
    try t.record(Mat{ .x = x, .y = y, .w = weight });
    return y;
}

const Norm = struct {
    x: V,
    w: V,
    y: V,
    inv: []f32,
    fn back(o: Norm, t: *Tape) !void {
        if (t.m.ctx != null) {
            try m5.rmsnormBwdGpu(
                &t.m.stream,
                try t.m.bindSlice(o.x.x, true),
                try t.m.bindSlice(o.w.x, true),
                try t.m.bindSlice(o.inv, true),
                try t.m.bindSlice(o.y.g, true),
                try t.m.bindSlice(o.x.g, true),
                try t.m.bindSlice(o.w.g, true),
                o.inv.len,
                o.w.x.len,
                true,
                true,
            );
            return;
        }
        try t.m.ops.rmsNormBwdOpt(o.x.x, o.w.x, o.inv, o.y.g, o.x.g, o.w.g, o.inv.len, o.w.x.len, true);
    }
};

fn norm(t: *Tape, x: V, w: Weight) !V {
    const v = try read(t, w);
    const inv = try t.a.alloc(f32, x.x.len / v.x.len);
    const y = try make(t, x.x.len);
    if (t.m.ctx != null) {
        try m5.rmsnormFwdGpu(
            &t.m.stream,
            try t.m.bindSlice(x.x, true),
            try t.m.bindSlice(v.x, true),
            try t.m.bindSlice(y.x, false),
            try t.m.bindSlice(inv, false),
            inv.len,
            v.x.len,
            t.m.c.norm_eps,
            true,
        );
    } else {
        try t.m.ops.rmsNormFwdOpt(x.x, v.x, y.x, inv, inv.len, v.x.len, t.m.c.norm_eps, true);
    }
    try t.record(Norm{ .x = x, .w = v, .y = y, .inv = inv });
    return y;
}

const Mix = struct {
    x: V,
    y: V,
    l: V,
    w: V,
    args: m5.Read,
    fn back(o: Mix, t: *Tape) !void {
        if (t.m.ctx != null) {
            const s = o.l.x.len;
            const d = o.w.x.len;
            const rows = o.y.x.len / d;
            try m5.wideResReadBwdGpu(
                &t.m.stream,
                try t.m.bindSlice(o.x.x, true),
                try t.m.bindSlice(o.l.x, true),
                try t.m.bindSlice(o.w.x, true),
                try t.m.bindSlice(o.y.g, true),
                try t.m.bindSlice(o.x.g, true),
                try t.m.bindSlice(o.l.g, true),
                try t.m.bindSlice(o.w.g, true),
                rows,
                s,
                d,
                o.args.eps,
                o.args.bf16,
                true,
                true,
            );
            return;
        }
        const dx = try t.tempGrad(o.x.x.len);
        defer t.m.a.free(dx);
        try t.m.kernels.wideReadBwd(o.args, o.y.g, dx, o.l.g, o.w.g);
        axpy(o.x.g, dx, 1);
    }
};

fn collapse(t: *Tape, x: V, reader: Weight, rms: Weight) !V {
    const l = try read(t, reader);
    const w = try read(t, rms);
    const y = try make(t, x.x.len / l.x.len);
    const args = m5.Read{ .x = x.x, .logits = l.x, .weight = w.x, .eps = t.m.c.norm_eps };
    if (t.m.ctx != null) {
        try m5.wideResReadGpu(
            &t.m.stream,
            try t.m.bindSlice(x.x, true),
            try t.m.bindSlice(l.x, true),
            try t.m.bindSlice(w.x, true),
            try t.m.bindSlice(y.x, false),
            y.x.len / w.x.len,
            l.x.len,
            w.x.len,
            args.eps,
            args.bf16,
        );
    } else {
        try t.m.kernels.wideReadFwd(args, y.x);
    }
    try t.record(Mix{ .args = args, .x = x, .y = y, .l = l, .w = w });
    return y;
}

const Write = struct {
    x: V,
    w: V,
    r: V,
    u: V,
    extra: ?V,
    y: V,
    args: m5.Write,
    fn back(o: Write, t: *Tape) !void {
        if (t.m.ctx != null) {
            const s = o.w.x.len;
            const d = o.args.dim;
            const rows = o.u.x.len / d;
            const u_g_buf = try t.m.bindSlice(o.u.g, true);
            try m5.wideResWriteBwdGpu(
                &t.m.stream,
                try t.m.bindSlice(o.x.x, true),
                try t.m.bindSlice(o.u.x, true),
                try t.m.bindSlice(o.w.x, true),
                try t.m.bindSlice(o.r.x, true),
                try t.m.bindSlice(o.y.g, true),
                try t.m.bindSlice(o.x.g, true),
                u_g_buf,
                try t.m.bindSlice(o.w.g, true),
                try t.m.bindSlice(o.r.g, true),
                rows,
                s,
                d,
                o.args.max_forget,
                true,
                true,
                true,
            );
            if (o.extra) |e| {
                try m5.copyGpu(&t.m.stream, u_g_buf, try t.m.bindSlice(e.g, false), o.u.g.len);
            }
            return;
        }
        const dx = try t.tempGrad(o.x.x.len);
        defer t.m.a.free(dx);
        try t.m.kernels.wideWriteBwd(o.args, o.y.g, dx, o.u.g, o.w.g, o.r.g);
        axpy(o.x.g, dx, 1);
        if (o.extra) |e| @memcpy(e.g, o.u.g);
    }
};

fn write(t: *Tape, x: V, c: Conn, u: V, extra: ?V) !V {
    const w = try read(t, c.write);
    const r = try read(t, c.ret);
    const y = try make(t, x.x.len);
    const args = m5.Write{ .x = x.x, .y = u.x, .dim = t.m.c.dim, .write = w.x, .retention = r.x, .max_forget = t.m.c.residual.wide_residual.retention.max_forget };
    if (t.m.ctx != null) {
        const u_buf = try t.m.bindSlice(u.x, true);
        if (extra) |e| try m5.axpyGpu(&t.m.stream, u_buf, try t.m.bindSlice(e.x, true), 1.0, u.x.len);
        try m5.wideResWriteGpu(
            &t.m.stream,
            try t.m.bindSlice(x.x, true),
            u_buf,
            try t.m.bindSlice(w.x, true),
            try t.m.bindSlice(r.x, true),
            try t.m.bindSlice(y.x, false),
            u.x.len / args.dim,
            w.x.len,
            args.dim,
            args.max_forget,
        );
    } else {
        if (extra) |e| axpy(u.x, e.x, 1);
        try t.m.kernels.wideWriteFwd(args, y.x);
    }
    try t.record(Write{ .args = args, .x = x, .y = y, .w = w, .r = r, .u = u, .extra = extra });
    return y;
}

const Act = struct {
    x: V,
    y: V,
    mode: m5.Ops.Cap,
    fn back(o: Act, t: *Tape) !void {
        if (t.m.ctx != null) {
            try m5.cappedSqReluBwdGpu(
                &t.m.stream,
                try t.m.bindSlice(o.x.x, true),
                try t.m.bindSlice(o.y.g, true),
                try t.m.bindSlice(o.x.g, true),
                o.x.x.len,
                o.mode,
                true,
            );
            return;
        }
        try t.m.kernels.activation(o.x.x, o.x.g, o.y.g, o.mode);
    }
};

fn activate(t: *Tape, x: V, routed: bool) !V {
    const op = Act{ .x = x, .y = try make(t, x.x.len), .mode = if (routed) .routed else .dense };
    if (t.m.ctx != null) {
        try m5.cappedSqReluFwdGpu(&t.m.stream, try t.m.bindSlice(x.x, true), try t.m.bindSlice(op.y.x, false), x.x.len, op.mode);
    } else {
        try t.m.kernels.activation(x.x, op.y.x, null, op.mode);
    }
    try t.record(op);
    return op.y;
}

const Conv = struct {
    x: V,
    y: V,
    w: []const f32,
    fn back(o: Conv, t: *Tape) !void {
        const c_dim = o.w.len / 4;
        if (t.m.ctx != null) {
            const x_b = try t.m.bindSlice(o.x.x, true);
            const w_b = try t.m.bindSlice(o.w, true);
            const dy_b = try t.m.bindSlice(o.y.g, true);
            const dx_b = try t.m.bindSlice(o.x.g, false);
            const dw_b = try t.m.stream.scratch.alloc(f32, o.w.len);
            var tok_off: usize = 0;
            for (t.win_lens) |wl| {
                const off = tok_off * c_dim;
                const stride = wl * c_dim;
                try m5.gdpConvBwdGpu(
                    &t.m.stream,
                    x_b.slice(f32, off, stride),
                    w_b,
                    dy_b.slice(f32, off, stride),
                    dx_b.slice(f32, off, stride),
                    dw_b,
                    wl,
                    c_dim,
                );
                tok_off += wl;
            }
            return;
        }
        const dw_discard = try t.a.alloc(f32, o.w.len);
        var tok_off: usize = 0;
        for (t.win_lens) |wl| {
            const off = tok_off * c_dim;
            const stride = wl * c_dim;
            try t.m.kernels.gdpConvBwd(o.x.x[off..][0..stride], o.w, o.y.g[off..][0..stride], o.x.g[off..][0..stride], dw_discard);
            tok_off += wl;
        }
    }
};

fn convolve(t: *Tape, x: V, weights: []const f32) !V {
    const y = try make(t, x.x.len);
    const c_dim = weights.len / 4;
    if (t.m.ctx != null) {
        const x_b = try t.m.bindSlice(x.x, true);
        const w_b = try t.m.bindSlice(weights, true);
        const y_b = try t.m.bindSlice(y.x, false);
        var tok_off: usize = 0;
        for (t.win_lens) |wl| {
            const off = tok_off * c_dim;
            const stride = wl * c_dim;
            try m5.gdpConvFwdGpu(&t.m.stream, x_b.slice(f32, off, stride), w_b, y_b.slice(f32, off, stride), wl, c_dim);
            tok_off += wl;
        }
    } else {
        var tok_off: usize = 0;
        for (t.win_lens) |wl| {
            const off = tok_off * c_dim;
            const stride = wl * c_dim;
            try t.m.kernels.gdpConvFwd(x.x[off..][0..stride], weights, y.x[off..][0..stride]);
            tok_off += wl;
        }
    }
    try t.record(Conv{ .x = x, .y = y, .w = weights });
    return y;
}

const Delta = struct {
    args: m5.Gdp,
    grad: m5.GdpGrad,
    state: []f32,
    gate: m5.NormGate,
    raw: V,
    y: V,
    dg: []f32,
    dw: []f32,
    fn back(o: Delta, t: *Tape) !void {
        const h = o.args.a_log.len;
        const dk = o.args.dk;
        const dv = o.args.dv;
        const rank = o.args.rank;
        const q_tok = h * dk;
        const k_tok = h * rank * dk;
        const v_tok = h * rank * dv;
        const b_tok = h * rank;
        const y_tok = h * dv;
        const st_tok = h * dk * dv;
        var max_wl: usize = 0;
        for (t.win_lens) |wl| if (wl > max_wl) {
            max_wl = wl;
        };
        if (t.m.ctx != null) {
            try m5.gdpNormGateBwdGpu(
                &t.m.stream,
                try t.m.bindSlice(o.gate.x, true),
                try t.m.bindSlice(o.gate.gate, true),
                try t.m.bindSlice(o.gate.weight, true),
                try t.m.bindSlice(o.y.g, true),
                try t.m.bindSlice(o.raw.g, false),
                try t.m.bindSlice(o.dg, false),
                try t.m.bindSlice(o.dw, true),
                o.gate.x.len / dv,
                o.gate.weight.len / dv,
                dv,
                o.gate.eps,
                o.gate.norm_before_gate,
                true,
            );
            const q_b = try t.m.bindSlice(o.args.q, true);
            const k_b = try t.m.bindSlice(o.args.k, true);
            const v_b = try t.m.bindSlice(o.args.v, true);
            const dec_b = try t.m.bindSlice(o.args.decay, true);
            const bet_b = try t.m.bindSlice(o.args.beta, true);
            const a_b = try t.m.bindSlice(o.args.a_log, true);
            const bias_b = try t.m.bindSlice(o.args.dt_bias, true);
            const dy_b = try t.m.bindSlice(o.raw.g, true);
            const dq_b = try t.m.bindSlice(o.grad.q, false);
            const dk_b = try t.m.bindSlice(o.grad.k, false);
            const dv_b = try t.m.bindSlice(o.grad.v, false);
            const ddec_b = try t.m.bindSlice(o.grad.decay, false);
            const dbet_b = try t.m.bindSlice(o.grad.beta, false);
            const da_b = try t.m.bindSlice(o.grad.a_log, true);
            const dbias_b = try t.m.bindSlice(o.grad.dt_bias, true);
            const recompute = o.state.len == 0;
            const st_all = if (!recompute) try t.m.bindSlice(o.state, true) else try t.m.stream.scratch.alloc(f32, max_wl * st_tok);
            const raw_tmp = if (recompute) try t.m.stream.scratch.alloc(f32, max_wl * y_tok) else dy_b;
            const multi = t.win_lens.len > 1;
            const da_tmp = if (multi) try t.m.stream.scratch.alloc(f32, h) else da_b;
            const dbias_tmp = if (multi) try t.m.stream.scratch.alloc(f32, h) else dbias_b;
            var tok_off: usize = 0;
            for (t.win_lens) |wl| {
                const gw = m5.GdpGpu{
                    .q = q_b.slice(f32, tok_off * q_tok, wl * q_tok),
                    .k = k_b.slice(f32, tok_off * k_tok, wl * k_tok),
                    .v = v_b.slice(f32, tok_off * v_tok, wl * v_tok),
                    .beta = bet_b.slice(f32, tok_off * b_tok, wl * b_tok),
                    .decay = dec_b.slice(f32, tok_off * h, wl * h),
                    .a_log = a_b,
                    .dt_bias = bias_b,
                    .t = wl,
                    .h = h,
                    .dk = dk,
                    .dv = dv,
                    .rank = rank,
                    .lower_bound = o.args.lower_bound,
                };
                const st_w = if (recompute) blk: {
                    const st_slice = st_all.slice(f32, 0, wl * st_tok);
                    try m5.gdpRecurrenceFwdGpu(&t.m.stream, gw, raw_tmp.slice(f32, 0, wl * y_tok), st_slice);
                    break :blk st_slice;
                } else st_all.slice(f32, tok_off * st_tok, wl * st_tok);
                try m5.gdpRecurrenceBwdGpu(&t.m.stream, gw, st_w, dy_b.slice(f32, tok_off * y_tok, wl * y_tok), .{
                    .q = dq_b.slice(f32, tok_off * q_tok, wl * q_tok),
                    .k = dk_b.slice(f32, tok_off * k_tok, wl * k_tok),
                    .v = dv_b.slice(f32, tok_off * v_tok, wl * v_tok),
                    .beta = dbet_b.slice(f32, tok_off * b_tok, wl * b_tok),
                    .decay = ddec_b.slice(f32, tok_off * h, wl * h),
                    .a_log = da_tmp,
                    .dt_bias = dbias_tmp,
                });
                if (multi) {
                    try m5.axpyGpu(&t.m.stream, da_b, da_tmp, 1.0, h);
                    try m5.axpyGpu(&t.m.stream, dbias_b, dbias_tmp, 1.0, h);
                }
                tok_off += wl;
            }
            return;
        }
        try t.m.kernels.gdpNormGateBwd(o.gate, o.y.g, o.raw.g, o.dg, o.dw);
        const recompute = o.state.len == 0;
        const multi = t.win_lens.len > 1;
        const da_tmp = if (multi) try t.a.alloc(f32, h) else o.grad.a_log;
        const dbias_tmp = if (multi) try t.a.alloc(f32, h) else o.grad.dt_bias;
        const state_tmp: []f32 = if (recompute) try t.gdpStateScratch(max_wl * st_tok) else &.{};
        const raw_tmp: []f32 = if (recompute) try t.a.alloc(f32, max_wl * y_tok) else &.{};
        var tok_off: usize = 0;
        for (t.win_lens) |wl| {
            var args_w = o.args;
            args_w.q = o.args.q[tok_off * q_tok ..][0 .. wl * q_tok];
            args_w.k = o.args.k[tok_off * k_tok ..][0 .. wl * k_tok];
            args_w.v = o.args.v[tok_off * v_tok ..][0 .. wl * v_tok];
            args_w.decay = o.args.decay[tok_off * h ..][0 .. wl * h];
            args_w.beta = o.args.beta[tok_off * b_tok ..][0 .. wl * b_tok];
            const st_w = if (recompute) blk: {
                const st_slice = state_tmp[0 .. wl * st_tok];
                try t.m.kernels.gdpRecurrenceFwd(args_w, raw_tmp[0 .. wl * y_tok], st_slice);
                break :blk st_slice;
            } else o.state[tok_off * st_tok ..][0 .. wl * st_tok];
            const grad_w = m5.GdpGrad{
                .q = o.grad.q[tok_off * q_tok ..][0 .. wl * q_tok],
                .k = o.grad.k[tok_off * k_tok ..][0 .. wl * k_tok],
                .v = o.grad.v[tok_off * v_tok ..][0 .. wl * v_tok],
                .decay = o.grad.decay[tok_off * h ..][0 .. wl * h],
                .beta = o.grad.beta[tok_off * b_tok ..][0 .. wl * b_tok],
                .a_log = da_tmp,
                .dt_bias = dbias_tmp,
            };
            try t.m.kernels.gdpRecurrenceBwd(args_w, st_w, o.raw.g[tok_off * y_tok ..][0 .. wl * y_tok], grad_w);
            if (multi) {
                axpy(o.grad.a_log, da_tmp, 1);
                axpy(o.grad.dt_bias, dbias_tmp, 1);
            }
            tok_off += wl;
        }
    }
};

fn gdp(t: *Tape, x: V, q: V, k: V, v: V, w: GDP) !V {
    const c = t.m.c.gdp;
    const gate = try linear(t, x, w.gate);
    const qc = try convolve(t, q, w.conv_f32[0]);
    const kc = try convolve(t, k, w.conv_f32[1]);
    const vc = try convolve(t, v, w.conv_f32[2]);
    const decay = try linear(t, x, w.decay);
    const beta = try linear(t, x, w.beta);
    const a = try read(t, w.a);
    const bias = try read(t, w.bias);
    const gain = try read(t, w.norm);
    const args = m5.Gdp{ .q = qc.x, .k = kc.x, .v = vc.x, .decay = decay.x, .beta = beta.x, .a_log = a.x, .dt_bias = bias.x, .dk = c.qk_head_dim, .dv = c.v_head_dim, .rank = c.num_householder, .lower_bound = (if (c.decay) |d| d.lower_bound else null) orelse -std.math.inf(f32) };
    const raw = try make(t, gate.x.len);
    const y = try make(t, gate.x.len);
    const h = a.x.len;
    const q_tok = h * c.qk_head_dim;
    const k_tok = h * c.num_householder * c.qk_head_dim;
    const v_tok = h * c.num_householder * c.v_head_dim;
    const b_tok = h * c.num_householder;
    const y_tok = h * c.v_head_dim;
    const st_tok = h * c.qk_head_dim * c.v_head_dim;
    var total_tok: usize = 0;
    var max_wl: usize = 0;
    for (t.win_lens) |wl| {
        total_tok += wl;
        if (wl > max_wl) max_wl = wl;
    }
    const recompute = t.grads != null and t.m.plan.recomputeGdpStateTokens(total_tok);
    const keep_all_state = t.grads != null and !recompute;
    var state: []f32 = &.{};
    const ng = m5.NormGate{ .x = raw.x, .gate = gate.x, .weight = gain.x, .dim = c.v_head_dim, .eps = t.m.c.norm_eps };
    if (t.m.ctx != null) {
        const q_b = try t.m.bindSlice(args.q, true);
        const k_b = try t.m.bindSlice(args.k, true);
        const v_b = try t.m.bindSlice(args.v, true);
        const dec_b = try t.m.bindSlice(args.decay, true);
        const bet_b = try t.m.bindSlice(args.beta, true);
        const a_b = try t.m.bindSlice(args.a_log, true);
        const bias_b = try t.m.bindSlice(args.dt_bias, true);
        const raw_b = try t.m.bindSlice(raw.x, false);
        // When recomputing (or inference), keep transient GDP state in stream scratch
        // (freed at syncGpu before backward) so layer arena never holds 2x state.
        const st_b = if (keep_all_state) blk: {
            state = try t.a.alloc(f32, total_tok * st_tok);
            break :blk try t.m.bindSlice(state, false);
        } else try t.m.stream.scratch.alloc(f32, max_wl * st_tok);
        var tok_off: usize = 0;
        for (t.win_lens) |wl| {
            const st_w = if (keep_all_state) st_b.slice(f32, tok_off * st_tok, wl * st_tok) else st_b.slice(f32, 0, wl * st_tok);
            try m5.gdpRecurrenceFwdGpu(&t.m.stream, .{
                .q = q_b.slice(f32, tok_off * q_tok, wl * q_tok),
                .k = k_b.slice(f32, tok_off * k_tok, wl * k_tok),
                .v = v_b.slice(f32, tok_off * v_tok, wl * v_tok),
                .beta = bet_b.slice(f32, tok_off * b_tok, wl * b_tok),
                .decay = dec_b.slice(f32, tok_off * h, wl * h),
                .a_log = a_b,
                .dt_bias = bias_b,
                .t = wl,
                .h = h,
                .dk = c.qk_head_dim,
                .dv = c.v_head_dim,
                .rank = c.num_householder,
                .lower_bound = args.lower_bound,
            }, raw_b.slice(f32, tok_off * y_tok, wl * y_tok), st_w);
            tok_off += wl;
        }
        try m5.gdpNormGateFwdGpu(
            &t.m.stream,
            raw_b,
            try t.m.bindSlice(gate.x, true),
            try t.m.bindSlice(gain.x, true),
            try t.m.bindSlice(y.x, false),
            gate.x.len / c.v_head_dim,
            gain.x.len / c.v_head_dim,
            c.v_head_dim,
            t.m.c.norm_eps,
            false,
            true,
        );
    } else {
        state = if (keep_all_state) try t.a.alloc(f32, total_tok * st_tok) else try t.gdpStateScratch(max_wl * st_tok);
        var tok_off: usize = 0;
        for (t.win_lens) |wl| {
            var args_w = args;
            args_w.q = args.q[tok_off * q_tok ..][0 .. wl * q_tok];
            args_w.k = args.k[tok_off * k_tok ..][0 .. wl * k_tok];
            args_w.v = args.v[tok_off * v_tok ..][0 .. wl * v_tok];
            args_w.decay = args.decay[tok_off * h ..][0 .. wl * h];
            args_w.beta = args.beta[tok_off * b_tok ..][0 .. wl * b_tok];
            const st_w = if (keep_all_state) state[tok_off * st_tok ..][0 .. wl * st_tok] else state[0 .. wl * st_tok];
            try t.m.kernels.gdpRecurrenceFwd(args_w, raw.x[tok_off * y_tok ..][0 .. wl * y_tok], st_w);
            tok_off += wl;
        }
        try t.m.kernels.gdpNormGateFwd(ng, y.x);
        try t.m.ops.roundBf16(y.x);
    }
    try t.record(Delta{ .args = args, .state = if (keep_all_state) state else &.{}, .raw = raw, .y = y, .gate = ng, .dg = gate.g, .dw = gain.g, .grad = .{ .q = qc.g, .k = kc.g, .v = vc.g, .decay = decay.g, .beta = beta.g, .a_log = a.g, .dt_bias = bias.g } });
    return y;
}

const Rank = struct {
    id: usize,
    score: f32,
    fn before(_: void, a: Rank, b: Rank) bool {
        return a.score > b.score or (a.score == b.score and a.id < b.id);
    }
};

fn layerNorm(x: []f32, w: Weight, b: Weight, eps: f32) void {
    const d = w.count();
    for (0..x.len / d) |i| {
        const r = row(x, i, d);
        var mean: f32 = 0;
        for (r) |v| mean += roundB(v);
        for (r) |*v| v.* = roundB(v.*) - mean / fl(d);
        const inv = 1 / @sqrt(dot(r, r) / fl(d) + eps);
        for (r, 0..) |*v, j| v.* = roundB(v.* * inv * w.tensor.at(j) + b.tensor.at(j));
    }
}

fn picks(t: *Tape, x: V, w: Indexer) ![]u32 {
    const c = t.m.c.dsa;
    var total_ids: usize = 0;
    var any_indexer = false;
    for (t.win_lens) |wl| {
        const top_w = @min(wl, c.topk);
        total_ids += wl * top_w;
        if (wl > top_w) any_indexer = true;
    }
    const ids = try t.a.alloc(u32, total_ids);
    if (!any_indexer) {
        var id_off: usize = 0;
        for (t.win_lens) |wl| {
            const top_w = @min(wl, c.topk);
            for (ids[id_off..][0 .. wl * top_w], 0..) |*id, i| id.* = @intCast(i % top_w);
            id_off += wl * top_w;
        }
        return ids;
    }
    var tmp = Arena.init(t.m.a);
    defer tmp.deinit();
    // The hard shortlist has no derivative. Never retain its projection tape.
    if (t.m.ctx != null) try t.m.syncGpu();
    var s = Tape{ .a = if (t.m.ctx != null) t.a else tmp.allocator(), .m = t.m, .p = t.p, .win_lens = t.win_lens };
    const xn = try s.a.dupe(f32, x.x);
    layerNorm(xn, w.qn, w.qb, c.norm_eps);
    const q = try linear(&s, .{ .x = xn }, w.q);
    const k = try exact(&s, x, w.k);
    const weights = try exact(&s, x, w.w);
    if (t.m.ctx != null) try t.m.syncGpu();
    layerNorm(k.x, w.kn, w.kb, c.norm_eps);
    try t.m.ops.roundBf16(weights.x);
    const q_tok = c.n_heads * c.head_dim;
    const k_tok = c.head_dim;
    const w_tok = c.n_heads;
    var tok_off: usize = 0;
    var id_off: usize = 0;
    for (t.win_lens) |wl| {
        const top_w = @min(wl, c.topk);
        const dst = ids[id_off..][0 .. wl * top_w];
        if (wl <= top_w) {
            for (dst, 0..) |*id, i| id.* = @intCast(i % top_w);
        } else {
            try t.m.kernels.dsaIndexerTopKFwd(.{
                .q = q.x[tok_off * q_tok ..][0 .. wl * q_tok],
                .k = k.x[tok_off * k_tok ..][0 .. wl * k_tok],
                .weights = weights.x[tok_off * w_tok ..][0 .. wl * w_tok],
                .dim = c.head_dim,
                .top_k = top_w,
                .fp8 = c.fp8_indexer,
            }, dst);
        }
        tok_off += wl;
        id_off += wl * top_w;
    }
    return ids;
}

const Attention = struct {
    args: m5.Mqa,
    y: V,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    fn back(o: Attention, t: *Tape) !void {
        const c = t.m.c;
        const h = c.n_heads;
        const dim = o.args.dim;
        const q_tok = h * dim;
        const kv_tok = dim;
        if (t.m.ctx != null) {
            const q_b = try t.m.bindSlice(o.args.q, true);
            const k_b = try t.m.bindSlice(o.args.k, true);
            const v_b = try t.m.bindSlice(o.args.v, true);
            const idx_b = try t.m.bindSlice(o.args.indices, true);
            const dy_b = try t.m.bindSlice(o.y.g, true);
            const dq_b = try t.m.bindSlice(o.dq, false);
            const dk_b = try t.m.bindSlice(o.dk, false);
            const dv_b = try t.m.bindSlice(o.dv, false);
            var tok_off: usize = 0;
            var id_off: usize = 0;
            for (t.win_lens) |wl| {
                const top_w = @min(wl, c.dsa.topk);
                try m5.dsaSparseMqaBwdGpu(
                    &t.m.stream,
                    .{
                        .q = q_b.slice(f32, tok_off * q_tok, wl * q_tok),
                        .k = k_b.slice(f32, tok_off * kv_tok, wl * kv_tok),
                        .v = v_b.slice(f32, tok_off * kv_tok, wl * kv_tok),
                        .indices = idx_b.slice(u32, id_off, wl * top_w),
                        .t = wl,
                        .h = h,
                        .dim = dim,
                        .top_k = top_w,
                        .storage = o.args.storage,
                    },
                    dy_b.slice(f32, tok_off * q_tok, wl * q_tok),
                    dq_b.slice(f32, tok_off * q_tok, wl * q_tok),
                    dk_b.slice(f32, tok_off * kv_tok, wl * kv_tok),
                    dv_b.slice(f32, tok_off * kv_tok, wl * kv_tok),
                );
                tok_off += wl;
                id_off += wl * top_w;
            }
            return;
        }
        var tok_off: usize = 0;
        var id_off: usize = 0;
        for (t.win_lens) |wl| {
            const top_w = @min(wl, c.dsa.topk);
            var args_w = o.args;
            args_w.q = o.args.q[tok_off * q_tok ..][0 .. wl * q_tok];
            args_w.k = o.args.k[tok_off * kv_tok ..][0 .. wl * kv_tok];
            args_w.v = o.args.v[tok_off * kv_tok ..][0 .. wl * kv_tok];
            args_w.indices = o.args.indices[id_off..][0 .. wl * top_w];
            args_w.top_k = top_w;
            try t.m.kernels.dsaSparseMqaBwd(
                args_w,
                o.y.g[tok_off * q_tok ..][0 .. wl * q_tok],
                o.dq[tok_off * q_tok ..][0 .. wl * q_tok],
                o.dk[tok_off * kv_tok ..][0 .. wl * kv_tok],
                o.dv[tok_off * kv_tok ..][0 .. wl * kv_tok],
            );
            tok_off += wl;
            id_off += wl * top_w;
        }
    }
};

fn attention(t: *Tape, x: V, q: V, k: V, v: V, w: Indexer) !V {
    const c = t.m.c;
    const h = c.n_heads;
    const dim = c.head_dim;
    const q_tok = h * dim;
    const kv_tok = dim;
    const args = m5.Mqa{ .q = q.x, .k = k.x, .v = v.x, .dim = dim, .storage = if (c.dsa.fp8_kv_cache) .fp8_kv else .bf16, .indices = try picks(t, x, w), .top_k = c.dsa.topk };
    const y = try make(t, q.x.len);
    if (t.m.ctx != null) {
        const q_b = try t.m.bindSlice(q.x, true);
        const k_b = try t.m.bindSlice(k.x, true);
        const v_b = try t.m.bindSlice(v.x, true);
        const idx_b = try t.m.bindSlice(args.indices, true);
        const y_b = try t.m.bindSlice(y.x, false);
        var tok_off: usize = 0;
        var id_off: usize = 0;
        for (t.win_lens) |wl| {
            const top_w = @min(wl, c.dsa.topk);
            try m5.dsaSparseMqaFwdGpu(
                &t.m.stream,
                .{
                    .q = q_b.slice(f32, tok_off * q_tok, wl * q_tok),
                    .k = k_b.slice(f32, tok_off * kv_tok, wl * kv_tok),
                    .v = v_b.slice(f32, tok_off * kv_tok, wl * kv_tok),
                    .indices = idx_b.slice(u32, id_off, wl * top_w),
                    .t = wl,
                    .h = h,
                    .dim = dim,
                    .top_k = top_w,
                    .storage = args.storage,
                },
                y_b.slice(f32, tok_off * q_tok, wl * q_tok),
            );
            tok_off += wl;
            id_off += wl * top_w;
        }
    } else {
        var tok_off: usize = 0;
        var id_off: usize = 0;
        for (t.win_lens) |wl| {
            const top_w = @min(wl, c.dsa.topk);
            var args_w = args;
            args_w.q = q.x[tok_off * q_tok ..][0 .. wl * q_tok];
            args_w.k = k.x[tok_off * kv_tok ..][0 .. wl * kv_tok];
            args_w.v = v.x[tok_off * kv_tok ..][0 .. wl * kv_tok];
            args_w.indices = args.indices[id_off..][0 .. wl * top_w];
            args_w.top_k = top_w;
            try t.m.kernels.dsaSparseMqaFwd(args_w, y.x[tok_off * q_tok ..][0 .. wl * q_tok]);
            tok_off += wl;
            id_off += wl * top_w;
        }
    }
    try t.record(Attention{ .args = args, .y = y, .dq = q.g, .dk = k.g, .dv = v.g });
    return y;
}

const Expert = struct {
    x: V,
    y: V,
    w: m5.Pair1,
    du: []f32,
    dv: []f32,
    fn back(o: Expert, t: *Tape) !void {
        try t.m.kernels.pair1LinearBwd(o.w, o.x.x, o.y.g, o.x.g, o.dv, o.du);
    }
};

fn half(a: A, x: []const f32) ![]f16 {
    const y = try a.alloc(f16, x.len);
    for (y, x) |*dst, src| dst.* = @floatCast(src);
    return y;
}

fn projection(t: *Tape, w: Pair, id: usize) !m5.Projection {
    const k = w.u.tensor.shape[1];
    const n = w.v.tensor.shape[1];
    const u = try slice(t, w.u, id * k, k);
    const v = try slice(t, w.v, id * n, n);
    const rate = w.codes.shape[4];
    const size = k / 16 * (n / 16) * rate;
    const raw = w.codes.raw[id * size * 2 ..][0 .. size * 2];
    const words = if (@intFromPtr(raw.ptr) % 2 == 0) std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(raw))) else blk: {
        const buf = try t.a.alloc(u16, size);
        @memcpy(std.mem.sliceAsBytes(buf), raw);
        break :blk buf;
    };
    const codes = m5.Pair1{ .trellis_pm = words, .suh = try half(t.a, u.x), .svh = try half(t.a, v.x), .n = @intCast(rate) };
    return .{ .w = codes, .du = u.g, .dv = v.g };
}

fn project(t: *Tape, x: V, w: Pair, id: usize, round: bool) !V {
    const p = try projection(t, w, id);
    const y = try make(t, x.x.len / p.w.suh.len * p.w.svh.len);
    try t.m.kernels.pair1LinearFwd(p.w, x.x, y.x);
    if (round) try t.m.ops.roundBf16(y.x);
    try t.record(Expert{ .x = x, .y = y, .w = p.w, .du = p.du, .dv = p.dv });
    return y;
}

const Route = struct {
    x: V,
    y: V,
    logits: V,
    ids: []usize,
    weights: []f32,
    groups: []Group,
    fn gpuNax(o: Route, t: *Tape, starts: []const usize, input: []const f32, out: []f32, dy: []const f32, dx: []f32, s: *Tape, comptime backward: bool) !void {
        const m = t.m;
        const ctx = &m.ctx.?;
        const z = m.c.moe.expert_latent_dim;
        const x_all = try m.bindSlice(input, true);
        const out_all = try m.bindSlice(out, false);
        const dy_all: m5.GpuBuf = if (backward) try m.bindSlice(dy, true) else undefined;
        const dx_all: m5.GpuBuf = if (backward) try m.bindSlice(dx, false) else undefined;
        for (o.groups) |group| {
            const g_start = starts[group.start];
            const g_end = starts[group.start + group.count];
            const g_rows = g_end - g_start;
            if (g_rows == 0) continue;
            var n_active: usize = 0;
            var max_rows: usize = 0;
            for (0..group.count) |j| {
                const cnt = starts[group.start + j + 1] - starts[group.start + j];
                if (cnt > 0) {
                    n_active += 1;
                    if (cnt > max_rows) max_rows = cnt;
                }
            }
            const seg_starts = try t.a.alloc(u32, n_active + 1);
            const expert_ids = try t.a.alloc(u32, n_active);
            const up_projs = try t.a.alloc(m5.Projection, n_active);
            const down_projs = try t.a.alloc(m5.Projection, n_active);
            var ai: usize = 0;
            var cur_row: u32 = 0;
            seg_starts[0] = 0;
            for (0..group.count) |j| {
                const cnt = starts[group.start + j + 1] - starts[group.start + j];
                if (cnt == 0) continue;
                expert_ids[ai] = @intCast(j);
                cur_row += @intCast(cnt);
                seg_starts[ai + 1] = cur_row;
                up_projs[ai] = try projection(s, group.up, j);
                down_projs[ai] = try projection(s, group.down, j);
                ai += 1;
            }
            const bm = nax.chooseRaggedBm(max_rows);
            const tile_map = try nax.buildRaggedTileMap(t.a, seg_starts, bm);
            const h = group.up.v.tensor.shape[1];
            const up_spec = try nax.Pair1Spec.init(z, h, @intCast(group.up.codes.shape[4]));
            const down_spec = try nax.Pair1Spec.init(h, z, @intCast(group.down.codes.shape[4]));
            const seg_b = try m.stream.scratch.upload(seg_starts);
            const eid_b = try m.stream.scratch.upload(expert_ids);
            const tmap_b = try m.stream.scratch.upload(tile_map);
            const up_codes = try m.bindWeight(group.up.codes.raw);
            const down_codes = try m.bindWeight(group.down.codes.raw);
            const x_grp = x_all.slice(f32, g_start * z, g_rows * z);
            const out_grp = out_all.slice(f32, g_start * z, g_rows * z);
            const a_bf16 = try m.stream.scratch.allocBytes(@max(g_rows * z * 2, 16));
            const b_f32 = try m.stream.scratch.alloc(f32, g_rows * h);
            const up_y = try m.stream.scratch.alloc(f32, g_rows * h);
            const up_raw: ?m5.GpuBuf = if (backward) try m.stream.scratch.alloc(f32, g_rows * h) else null;
            const act_y = try m.stream.scratch.alloc(f32, g_rows * h);
            const a2_bf16 = try m.stream.scratch.allocBytes(@max(g_rows * h * 2, 16));
            const b2_f32 = try m.stream.scratch.alloc(f32, g_rows * z);
            const down_raw: ?m5.GpuBuf = if (backward) try m.stream.scratch.alloc(f32, g_rows * z) else null;
            const pass = m.stream.beginCmd();
            // Up pre-H128
            for (0..n_active) |i| {
                const r0 = seg_starts[i];
                const cnt = seg_starts[i + 1] - r0;
                const suh = try m.bindSlice(up_projs[i].w.suh, true);
                try nax.encodeH128PreBf16(ctx, pass.*, x_grp.slice(f32, r0 * z, cnt * z).bound(), suh.bound(), a_bf16.sliceBytes(r0 * z * 2, cnt * z * 2).bound(), cnt, z);
            }
            // Up ragged NAX GEMM
            try nax.pair1RaggedGemm(ctx, pass.*, up_spec, a_bf16.bound(), up_codes.bound(), eid_b.bound(), seg_b.bound(), tmap_b.bound(), b_f32.bound(), tile_map.len, bm, false, false);
            // Up post-H128
            for (0..n_active) |i| {
                const r0 = seg_starts[i];
                const cnt = seg_starts[i + 1] - r0;
                const svh = try m.bindSlice(up_projs[i].w.svh, true);
                const raw_e: ?nax.Bound = if (up_raw) |ur| ur.slice(f32, r0 * h, cnt * h).bound() else null;
                try nax.encodeH128PostF32(ctx, pass.*, b_f32.slice(f32, r0 * h, cnt * h).bound(), svh.bound(), up_y.slice(f32, r0 * h, cnt * h).bound(), raw_e, cnt, h, true, false);
            }
            // Routed activation
            try m5.cappedSqReluFwdGpu(&m.stream, up_y, act_y, g_rows * h, .routed);
            // Down pre-H128
            for (0..n_active) |i| {
                const r0 = seg_starts[i];
                const cnt = seg_starts[i + 1] - r0;
                const suh = try m.bindSlice(down_projs[i].w.suh, true);
                try nax.encodeH128PreBf16(ctx, pass.*, act_y.slice(f32, r0 * h, cnt * h).bound(), suh.bound(), a2_bf16.sliceBytes(r0 * h * 2, cnt * h * 2).bound(), cnt, h);
            }
            // Down ragged NAX GEMM
            try nax.pair1RaggedGemm(ctx, pass.*, down_spec, a2_bf16.bound(), down_codes.bound(), eid_b.bound(), seg_b.bound(), tmap_b.bound(), b2_f32.bound(), tile_map.len, bm, false, false);
            // Down post-H128
            for (0..n_active) |i| {
                const r0 = seg_starts[i];
                const cnt = seg_starts[i + 1] - r0;
                const svh = try m.bindSlice(down_projs[i].w.svh, true);
                const raw_e: ?nax.Bound = if (down_raw) |dr| dr.slice(f32, r0 * z, cnt * z).bound() else null;
                try nax.encodeH128PostF32(ctx, pass.*, b2_f32.slice(f32, r0 * z, cnt * z).bound(), svh.bound(), out_grp.slice(f32, r0 * z, cnt * z).bound(), raw_e, cnt, z, false, false);
            }
            if (backward) {
                const dy_grp = dy_all.slice(f32, g_start * z, g_rows * z);
                const dx_grp = dx_all.slice(f32, g_start * z, g_rows * z);
                const d_act = try m.stream.scratch.alloc(f32, g_rows * h);
                const down_raw_in = try m.stream.scratch.alloc(f32, g_rows * h);
                const up_raw_in = try m.stream.scratch.alloc(f32, g_rows * z);
                // Down bwd pre-H128 (reuse a_bf16)
                for (0..n_active) |i| {
                    const r0 = seg_starts[i];
                    const cnt = seg_starts[i + 1] - r0;
                    const svh = try m.bindSlice(down_projs[i].w.svh, true);
                    try nax.encodeH128PreBf16(ctx, pass.*, dy_grp.slice(f32, r0 * z, cnt * z).bound(), svh.bound(), a_bf16.sliceBytes(r0 * z * 2, cnt * z * 2).bound(), cnt, z);
                }
                // Down bwd ragged NAX GEMM (reuse b_f32)
                try nax.pair1RaggedGemm(ctx, pass.*, down_spec, a_bf16.bound(), down_codes.bound(), eid_b.bound(), seg_b.bound(), tmap_b.bound(), b_f32.bound(), tile_map.len, bm, true, false);
                // Down bwd post-H128 + scale grads
                for (0..n_active) |i| {
                    const r0 = seg_starts[i];
                    const cnt = seg_starts[i + 1] - r0;
                    const suh = try m.bindSlice(down_projs[i].w.suh, true);
                    try nax.encodeH128PostF32(ctx, pass.*, b_f32.slice(f32, r0 * h, cnt * h).bound(), suh.bound(), d_act.slice(f32, r0 * h, cnt * h).bound(), down_raw_in.slice(f32, r0 * h, cnt * h).bound(), cnt, h, false, false);
                }
                for (0..n_active) |i| {
                    const r0 = seg_starts[i];
                    const cnt = seg_starts[i + 1] - r0;
                    const du_e: ?nax.Bound = if (down_projs[i].du.len > 0) (try m.bindSlice(down_projs[i].du, false)).bound() else null;
                    const dv_e: ?nax.Bound = if (down_projs[i].dv.len > 0) (try m.bindSlice(down_projs[i].dv, false)).bound() else null;
                    try nax.pair1BwdScales(ctx, pass.*, down_spec, cnt, act_y.slice(f32, r0 * h, cnt * h).bound(), down_raw_in.slice(f32, r0 * h, cnt * h).bound(), du_e, dy_grp.slice(f32, r0 * z, cnt * z).bound(), down_raw.?.slice(f32, r0 * z, cnt * z).bound(), dv_e, false);
                }
                // Routed activation bwd (in-place d_act)
                try m5.cappedSqReluBwdGpu(&m.stream, up_y, d_act, d_act, g_rows * h, .routed, false);
                // Up bwd pre-H128 (reuse a2_bf16)
                for (0..n_active) |i| {
                    const r0 = seg_starts[i];
                    const cnt = seg_starts[i + 1] - r0;
                    const svh = try m.bindSlice(up_projs[i].w.svh, true);
                    try nax.encodeH128PreBf16(ctx, pass.*, d_act.slice(f32, r0 * h, cnt * h).bound(), svh.bound(), a2_bf16.sliceBytes(r0 * h * 2, cnt * h * 2).bound(), cnt, h);
                }
                // Up bwd ragged NAX GEMM (reuse b2_f32)
                try nax.pair1RaggedGemm(ctx, pass.*, up_spec, a2_bf16.bound(), up_codes.bound(), eid_b.bound(), seg_b.bound(), tmap_b.bound(), b2_f32.bound(), tile_map.len, bm, true, false);
                // Up bwd post-H128 + scale grads
                for (0..n_active) |i| {
                    const r0 = seg_starts[i];
                    const cnt = seg_starts[i + 1] - r0;
                    const suh = try m.bindSlice(up_projs[i].w.suh, true);
                    try nax.encodeH128PostF32(ctx, pass.*, b2_f32.slice(f32, r0 * z, cnt * z).bound(), suh.bound(), dx_grp.slice(f32, r0 * z, cnt * z).bound(), up_raw_in.slice(f32, r0 * z, cnt * z).bound(), cnt, z, false, false);
                }
                for (0..n_active) |i| {
                    const r0 = seg_starts[i];
                    const cnt = seg_starts[i + 1] - r0;
                    const du_e: ?nax.Bound = if (up_projs[i].du.len > 0) (try m.bindSlice(up_projs[i].du, false)).bound() else null;
                    const dv_e: ?nax.Bound = if (up_projs[i].dv.len > 0) (try m.bindSlice(up_projs[i].dv, false)).bound() else null;
                    try nax.pair1BwdScales(ctx, pass.*, up_spec, cnt, x_grp.slice(f32, r0 * z, cnt * z).bound(), up_raw_in.slice(f32, r0 * z, cnt * z).bound(), du_e, d_act.slice(f32, r0 * h, cnt * h).bound(), up_raw.?.slice(f32, r0 * h, cnt * h).bound(), dv_e, false);
                }
            }
            m.stream.recordDispatch();
            if (g_rows * h > 16_000_000) try m.syncGpu();
        }
        try m.syncGpu();
    }

    fn gpu(o: Route, t: *Tape, starts: []const usize, slots: []const usize, dw: []f32, comptime backward: bool) !void {
        const c = t.m.c.moe;
        const d = c.expert_latent_dim;
        const k = c.num_experts_per_tok;
        if (backward) try t.m.syncGpu();
        // This tape contains only the sign leaves. Consume their gradients
        // after all experts finish, before the layer arena is rewound.
        var s = Tape{ .a = t.a, .m = t.m, .p = t.p, .grads = if (backward) t.grads else null, .divisor = t.divisor };
        const input = try t.a.alloc(f32, slots.len * d);
        const out = try t.a.alloc(f32, input.len);
        const dx = if (backward) try t.a.alloc(f32, input.len) else &.{};
        const dy = if (backward) try t.a.alloc(f32, input.len) else &.{};
        for (slots, 0..) |slot, i| {
            @memcpy(row(input, i, d), o.x.row(slot / k, d).x);
            if (backward) for (row(dy, i, d), o.y.row(slot / k, d).g) |*v, g| {
                v.* = g * o.weights[slot];
            };
        }
        if (t.m.use_nax) {
            try o.gpuNax(t, starts, input, out, dy, dx, &s, backward);
        } else {
            const jobs = try t.a.alloc(m5.Routed, c.num_experts);
            var count: usize = 0;
            for (o.groups) |group| for (0..group.count) |j| {
                const id = group.start + j;
                const n = starts[id + 1] - starts[id];
                if (n == 0) continue;
                jobs[count] = .{ .up = try projection(&s, group.up, j), .down = try projection(&s, group.down, j), .count = n };
                count += 1;
            };
            try Backend.routedExperts(t.m, jobs[0..count], input, out, dy, dx);
        }
        for (slots, 0..) |slot, i| {
            const dst = o.y.row(slot / k, d);
            if (backward) {
                dw[slot] = dot(dst.g, row(out, i, d));
                axpy(o.x.row(slot / k, d).g, row(dx, i, d), 1);
            } else axpy(dst.x, row(out, i, d), o.weights[slot]);
        }
        try s.reverse();
    }
    fn apply(o: Route, t: *Tape, comptime backward: bool) !void {
        const c = t.m.c.moe;
        const d = c.expert_latent_dim;
        const k = c.num_experts_per_tok;
        const len = o.x.x.len / d;
        const starts = try t.a.alloc(usize, c.num_experts + 1);
        @memset(starts, 0);
        for (o.ids) |id| starts[id + 1] += 1;
        for (1..starts.len) |i| starts[i] += starts[i - 1];
        const slots = try t.a.alloc(usize, o.ids.len);
        const next = try t.a.dupe(usize, starts);
        for (o.ids, 0..) |id, i| {
            slots[next[id]] = i;
            next[id] += 1;
        }
        const dw = if (backward) try zeros(t.a, o.ids.len) else &.{};
        if (!t.m.kernels.force_cpu) {
            try o.gpu(t, starts, slots, dw, backward);
        } else for (o.groups) |group| for (0..group.count) |j| {
            const id = group.start + j;
            const indices = slots[starts[id]..starts[id + 1]];
            if (indices.len == 0) continue;
            var tmp = Arena.init(t.m.a);
            defer tmp.deinit();
            var s = Tape{ .a = tmp.allocator(), .m = t.m, .p = t.p, .grads = if (backward) t.grads else null, .divisor = t.divisor };
            const input = try make(&s, indices.len * d);
            for (indices, 0..) |slot, i| @memcpy(input.row(i, d).x, o.x.row(slot / k, d).x);
            const up = try project(&s, input, group.up, j, true);
            const out = try project(&s, try activate(&s, up, true), group.down, j, false);
            for (indices, 0..) |slot, i| {
                const dst = o.y.row(slot / k, d);
                const val = out.row(i, d);
                if (backward) {
                    dw[slot] = dot(dst.g, val.x);
                    axpy(val.g, dst.g, o.weights[slot]);
                } else axpy(dst.x, val.x, o.weights[slot]);
            }
            if (backward) {
                try s.reverse();
                for (indices, 0..) |slot, i| axpy(o.x.row(slot / k, d).g, input.row(i, d).g, 1);
            }
        };
        if (t.m.plan.streaming_codes) {
            for (o.groups) |g| {
                evictColdPages(g.up.codes.raw);
                evictColdPages(g.down.codes.raw);
            }
        }
        if (backward) for (0..len) |i| {
            const avg = dot(row(dw, i, k), row(o.weights, i, k)) / c.routed_scale;
            for (i * k..i * k + k) |slot| {
                const idx = i * c.num_experts + o.ids[slot];
                o.logits.g[idx] += (dw[slot] - avg) * o.weights[slot] * (1 - sigmoid(o.logits.x[idx]));
            }
        };
    }
    fn back(o: Route, t: *Tape) !void {
        const ga_before = t.m.prof.grad_accum;
        const ts = t.m.prof.start(t.m.io);
        try o.apply(t, true);
        if (t.m.prof.enabled) {
            const dt = elapsed(t.m.io, ts);
            const ga = t.m.prof.grad_accum - ga_before;
            t.m.prof.bwd_moe += @max(0, dt - ga);
        }
    }
};

fn routeExperts(t: *Tape, x: V, w: Moe, counts: ?[]u64) !V {
    const c = t.m.c.moe;
    const logits = try exact(t, x, w.gate);
    const latent = try linear(t, x, w.down);
    const bias = try read(t, w.bias);
    try t.m.syncGpu();
    const len = x.x.len / t.m.c.dim;
    const k = c.num_experts_per_tok;
    const ranks = try t.a.alloc(Rank, c.num_experts);
    const op = Route{
        .x = latent,
        .y = try V.make(t.a, latent.x.len, t.grads != null),
        .logits = logits,
        .ids = try t.a.alloc(usize, len * k),
        .weights = try zeros(t.a, len * k),
        .groups = w.groups,
    };
    for (0..len) |i| {
        const scores = logits.row(i, c.num_experts).x;
        // Bias changes only the discrete selection. Mixing uses unbiased sigmoids.
        for (ranks, scores, bias.x, 0..) |*r, v, b, j| {
            if (!std.math.isFinite(v) or !std.math.isFinite(b)) return error.InvalidRouter;
            r.* = .{ .id = j, .score = (if (c.router_bias_space == .score) sigmoid(v) else v) + b };
        }
        if (t.m.kernels.force_cpu) {
            std.sort.pdq(Rank, ranks, {}, Rank.before);
        } else {
            // Keep the same tie order without sorting hundreds of discarded scores.
            std.sort.insertion(Rank, ranks[0..k], {}, Rank.before);
            for (ranks[k..]) |r| {
                if (!Rank.before({}, r, ranks[k - 1])) continue;
                var j = k - 1;
                while (j > 0 and Rank.before({}, r, ranks[j - 1])) : (j -= 1) ranks[j] = ranks[j - 1];
                ranks[j] = r;
            }
        }
        var sum: f32 = 0;
        for (ranks[0..k], 0..) |r, j| {
            op.ids[i * k + j] = r.id;
            op.weights[i * k + j] = sigmoid(scores[r.id]);
            sum += op.weights[i * k + j];
            if (counts) |cnt| cnt[r.id] += 1;
        }
        if (!(sum > 0) or !std.math.isFinite(sum)) return error.InvalidRouter;
        scale(row(op.weights, i, k), c.routed_scale / sum);
    }
    // Reverse already reconstructs every active expert to obtain sign gradients.
    // Save the small latent sum to avoid a third expert pass during replay.
    if (t.grads != null and t.routed_sum != null) {
        @memcpy(op.y.x, t.routed_sum.?);
    } else {
        const ts_moe = t.m.prof.start(t.m.io);
        try op.apply(t, false);
        t.m.prof.stop(t.m.io, ts_moe, &t.m.prof.fwd_moe);
        if (t.routed_sum) |sum| @memcpy(sum, op.y.x);
    }
    try t.record(op);
    if (t.m.ctx != null) {
        try m5.roundBf16Gpu(&t.m.stream, try t.m.bindSlice(op.y.x, true), op.y.x.len);
    } else {
        try t.m.ops.roundBf16(op.y.x);
    }
    return linear(t, try norm(t, op.y, w.norm), w.up);
}

fn block(t: *Tape, l: Layer, x: V, counts: ?[]u64) !V {
    const a = try collapse(t, x, l.conn.read, l.conn.norm);
    const q = try linear(t, a, l.q);
    const k = try linear(t, a, l.k);
    const v = try linear(t, a, l.v);
    const mixed = switch (l.mixer) {
        .gdp => |g| try gdp(t, a, q, k, v, g),
        .dsa => |w| try attention(t, a, q, k, v, w),
    };
    const mid = try write(t, x, l.conn, try linear(t, mixed, l.o), null);
    const f = l.ffn orelse return mid;
    const b = try collapse(t, mid, f.conn.read, f.conn.norm);
    const up = try linear(t, b, f.mlp.up);
    const shared = try linear(t, try activate(t, up, false), f.mlp.down);
    // The shortcut reads the pre-attention streams, shared experts read mid.
    const extra = if (f.moe) |w| try routeExperts(t, try collapse(t, x, w.reader, w.pre), w, counts) else null;
    return write(t, mid, f.conn, shared, extra);
}

fn headLoss(t: *Tape, x: V, teacher: []const u16, chunk: usize) !f64 {
    const m = t.m;
    const ts_fwd = m.prof.start(m.io);
    const ref = try t.a.alloc(f32, teacher.len);
    try m.ops.bf16Unpack(teacher, ref);
    const h = try collapse(t, x, m.readout, m.norm);
    const kl_sum = try Backend.chunkedKlHead(m, fast(m.head, m.head_scales), h.x, ref, chunk, if (t.grads != null) h.g else null);
    m.prof.stop(m.io, ts_fwd, &m.prof.fwd_head);
    if (!std.math.isFinite(kl_sum)) return error.NonfiniteTrainingLoss;
    const ts_bwd = m.prof.start(m.io);
    try t.reverse();
    m.prof.stop(m.io, ts_bwd, &m.prof.bwd_head);
    return kl_sum;
}

fn elapsed(io: std.Io, ts: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(ts.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;
}

fn runBatch(m: *Model, p: []const Buf, batch: types.BatchView, chunk: usize, target: f32, grads: ?[]Buf, counts: ?[]u64) !types.GradStepResult {
    try validate(m, p);
    const d = m.c.dim;
    const n = batch.tokens.len;
    const e = m.c.moe.num_experts;
    if (n == 0 or chunk == 0 or batch.batch_size == 0 or d != batch.hidden_dim or batch.teacher_top_bf16.len != try std.math.mul(usize, n, d)) return error.ShapeMismatch;
    const uniform_lens: []usize = if (batch.win_lens.len == 0) try m.a.alloc(usize, batch.batch_size) else &.{};
    defer if (uniform_lens.len > 0) m.a.free(uniform_lens);
    const all_win_lens: []const usize = if (batch.win_lens.len > 0) blk: {
        if (batch.win_lens.len != batch.batch_size) return error.ShapeMismatch;
        var tok_sum: usize = 0;
        for (batch.win_lens) |wl| {
            if (wl == 0) return error.ShapeMismatch;
            tok_sum = std.math.add(usize, tok_sum, wl) catch return error.ShapeMismatch;
        }
        if (tok_sum != n) return error.ShapeMismatch;
        break :blk batch.win_lens;
    } else blk: {
        if (n != try std.math.mul(usize, batch.seq_len, batch.batch_size)) return error.ShapeMismatch;
        @memset(uniform_lens, batch.seq_len);
        break :blk uniform_lens;
    };
    if (grads) |g| {
        try validate(m, g);
        for (g) |v| @memset(v.data, 0);
    }
    const denom: f64 = @floatFromInt(n);
    var total: f64 = 0;
    var times: types.StageTimes = .{};
    m.prof = .{ .enabled = std.c.getenv("SUSHI_TUNE_PROFILE") != null };
    const training = grads != null;
    const has_gpu = m.ctx != null;
    const step_ckpt_bpt: usize = if (training) m.plan.ckpt_bytes_per_token else 4 * d * @sizeOf(f32);
    var max_chunk_tok: usize = 0;
    var max_super_k: usize = 0;
    {
        var ws: usize = 0;
        while (ws < all_win_lens.len) {
            const first_wl = all_win_lens[ws];
            if (step_ckpt_bpt > 0) {
                const single_win_ckpt = std.math.mul(usize, first_wl, step_ckpt_bpt) catch return error.WindowExceedsMemoryBudget;
                if (single_win_ckpt > m.plan.ckpt_budget_bytes) return error.WindowExceedsMemoryBudget;
            }
            var we = ws + 1;
            var chunk_tok: usize = first_wl;
            while (we < all_win_lens.len and chunk_tok +| all_win_lens[we] <= m.plan.max_super_tokens) {
                if (step_ckpt_bpt > 0) {
                    const next_ckpt = std.math.mul(usize, chunk_tok + all_win_lens[we], step_ckpt_bpt) catch break;
                    if (next_ckpt > m.plan.ckpt_budget_bytes) break;
                }
                chunk_tok += all_win_lens[we];
                we += 1;
            }
            if (chunk_tok > max_chunk_tok) max_chunk_tok = chunk_tok;
            if (we - ws > max_super_k) max_super_k = we - ws;
            ws = we;
        }
    }
    {
        const ts_ckpt = m.prof.start(m.io);
        try m.ckpt.ensure(m.a, m.layers, m.c, max_chunk_tok, training, has_gpu, m.plan.ckpt_budget_bytes);
        m.prof.stop(m.io, ts_ckpt, &m.prof.ckpt);
    }
    defer {
        if (m.ctx != null) {
            m.layer.trimTo(1024 << 20);
            m.scratch.trimTo(1024 << 20);
            m.stream.scratch.trimTo(1024 << 20);
        }
    }
    // Pack contiguous variable-length or uniform windows into one super-batch so MoE and trunk
    // projections saturate 64x64 tiles while GDP/DSA respect per-window boundaries.
    var b_start: usize = 0;
    var tok_cursor: usize = 0;
    while (b_start < all_win_lens.len) {
        var b_end = b_start + 1;
        var t_total: usize = all_win_lens[b_start];
        while (b_end < all_win_lens.len and t_total +| all_win_lens[b_end] <= m.plan.max_super_tokens) {
            if (step_ckpt_bpt > 0) {
                const next_ckpt = std.math.mul(usize, t_total + all_win_lens[b_end], step_ckpt_bpt) catch break;
                if (next_ckpt > m.plan.ckpt_budget_bytes) break;
            }
            t_total += all_win_lens[b_end];
            b_end += 1;
        }
        const chunk_lens = all_win_lens[b_start..b_end];
        const size = t_total * 3 * d;
        var ts = std.Io.Timestamp.now(m.io, .awake);
        const fwd_moe_before = m.prof.fwd_moe;
        const ckpt_before = m.prof.ckpt;
        var x = if (training) m.ckpt.slots[0].stream[0..size] else m.ckpt.eval_stream[0..size];
        const embeds = if (training) m.ckpt.embeds[0 .. t_total * d] else m.ckpt.eval_embeds[0 .. t_total * d];
        try gather(m.kernels, fast(m.embed, m.embed_scales), batch.tokens[tok_cursor..][0..t_total], embeds);
        for (0..t_total) |i| {
            const emb = row(embeds, i, d);
            @memcpy(row(x, i * 3, d), emb);
            @memcpy(row(x, i * 3 + 1, d), emb);
            @memcpy(row(x, i * 3 + 2, d), emb);
        }
        for (m.layers, 0..) |l, i| {
            const routed_slice: ?[]f32 = if (training and has_gpu and l.ffn != null and l.ffn.?.moe != null)
                m.ckpt.slots[i].routed_sum[0 .. t_total * m.c.moe.expert_latent_dim]
            else
                null;
            var t = Tape{ .a = m.layerAllocator(), .m = m, .p = p, .routed_sum = routed_slice, .win_lens = chunk_lens };
            const blk_in = if (has_gpu) try t.a.dupe(f32, x) else x;
            const y = try block(&t, l, .{ .x = blk_in }, if (counts) |cnt| cnt[i * e ..][0..e] else null);
            try m.syncGpu();
            const ts_cp = m.prof.start(m.io);
            x = if (training) m.ckpt.slots[i + 1].stream[0..size] else m.ckpt.eval_stream[0..size];
            @memcpy(x, y.x);
            m.prof.stop(m.io, ts_cp, &m.prof.ckpt);
        }
        const fwd_dt = elapsed(m.io, ts);
        times.forward_s += fwd_dt;
        if (m.prof.enabled) {
            const moe_dt = m.prof.fwd_moe - fwd_moe_before;
            const cp_dt = m.prof.ckpt - ckpt_before;
            m.prof.fwd_trunk += @max(0, fwd_dt - moe_dt - cp_dt);
        }
        ts = std.Io.Timestamp.now(m.io, .awake);
        const dy: []f32 = if (training) blk: {
            const buf = m.ckpt.dy[0..size];
            @memset(buf, 0);
            break :blk buf;
        } else &.{};
        {
            var t = Tape{ .a = m.layerAllocator(), .m = m, .p = p, .grads = grads, .divisor = denom, .win_lens = chunk_lens };
            const head_in = if (has_gpu) try t.a.dupe(f32, x) else x;
            const head_dy = if (has_gpu and training) try zeros(t.a, size) else dy;
            total += try headLoss(&t, .{ .x = head_in, .g = head_dy }, batch.teacher_top_bf16[tok_cursor * d ..][0 .. t_total * d], chunk);
            if (has_gpu and training) @memcpy(dy, head_dy);
        }
        times.head_s += elapsed(m.io, ts);
        if (!training) {
            b_start = b_end;
            tok_cursor += t_total;
            continue;
        }
        ts = std.Io.Timestamp.now(m.io, .awake);
        const bwd_moe_before = m.prof.bwd_moe;
        const ga_before = m.prof.grad_accum;
        const bwd_ckpt_before = m.prof.ckpt;
        var divisor = denom;
        var i = m.layers.len;
        while (i != 0) {
            i -= 1;
            const l = m.layers[i];
            divisor *= m.ops.rescaledCotangent(dy, target);
            const routed_slice: ?[]f32 = if (has_gpu and l.ffn != null and l.ffn.?.moe != null)
                m.ckpt.slots[i].routed_sum[0 .. t_total * m.c.moe.expert_latent_dim]
            else
                null;
            var t = Tape{ .a = m.layerAllocator(), .m = m, .p = p, .grads = grads, .divisor = divisor, .routed_sum = routed_slice, .win_lens = chunk_lens };
            const blk_in = if (has_gpu) try t.a.dupe(f32, m.ckpt.slots[i].stream[0..size]) else m.ckpt.slots[i].stream[0..size];
            const input = V{ .x = blk_in, .g = try zeros(t.a, size) };
            const y = try block(&t, l, input, null);
            try m.syncGpu();
            const ts_cp = m.prof.start(m.io);
            @memcpy(y.g, dy);
            m.prof.stop(m.io, ts_cp, &m.prof.ckpt);
            try t.reverse();
            if (t.gdp_state_allocs > m.last_gdp_recompute_allocs) m.last_gdp_recompute_allocs = t.gdp_state_allocs;
            const ts_cp2 = m.prof.start(m.io);
            @memcpy(dy, input.g);
            m.prof.stop(m.io, ts_cp2, &m.prof.ckpt);
        }
        const bwd_dt = elapsed(m.io, ts);
        times.backward_s += bwd_dt;
        if (m.prof.enabled) {
            const moe_dt = m.prof.bwd_moe - bwd_moe_before;
            const ga_dt = m.prof.grad_accum - ga_before;
            const cp_dt = m.prof.ckpt - bwd_ckpt_before;
            m.prof.bwd_trunk += @max(0, bwd_dt - moe_dt - ga_dt - cp_dt);
        }
        b_start = b_end;
        tok_cursor += t_total;
    }
    m.prof.report(n, max_super_k, batch.batch_size);

    return .{ .mean_kl = total / @as(f64, @floatFromInt(n)), .n_tokens = n, .stage = times };
}

const Window = struct {
    fn load(ptr: *const anyopaque, a: A, ids: []const usize) !types.OwnedBatch {
        const b: *const types.BatchView = @ptrCast(@alignCast(ptr));
        if (ids.len != 1 or ids[0] != 0) return error.InvalidWindow;
        const tokens = try a.dupe(u32, b.tokens);
        errdefer a.free(tokens);
        const top = try a.dupe(u16, b.teacher_top_bf16);
        var view = b.*;
        view.tokens = tokens;
        view.teacher_top_bf16 = top;
        return .{ .tokens_owned = tokens, .top_owned = top, .view = view };
    }
    fn count(_: *const anyopaque) usize {
        return 1;
    }
    fn length(ptr: *const anyopaque, _: usize) usize {
        const b: *const types.BatchView = @ptrCast(@alignCast(ptr));
        return b.seq_len;
    }
};

const Tiny = struct {
    a: A,
    sb: pack.ShardBuilder,
    rng: std.Random.DefaultPrng = .init(51),
    map: std.json.ArrayHashMap(Bytes) = .{},
    fn add(t: *Tiny, key: Bytes, dt: Bytes, shape: []const usize, value: f32) !void {
        var n: usize = 1;
        for (shape) |d| n *= d;
        const bytes = try t.a.alloc(u8, n * @as(usize, if (eq(dt, "F32") or eq(dt, "I32") or eq(dt, "U32")) 4 else 2));
        if (eq(dt, "U32")) @memcpy(bytes, std.mem.asBytes(&[4]u32{ 3, 128, 36, 28 })) else if (eq(dt, "U16") or eq(dt, "I32")) t.rng.random().bytes(bytes) else for (0..n) |i| {
            const v = if (value == 0) (t.rng.random().float(f32) - 0.5) * 0.25 else value;
            store(bytes, dt, i, v);
        }
        try t.sb.add(key, dt, shape, bytes);
        try t.map.map.put(t.a, key, "tiny.safetensors");
    }
    fn dense(t: *Tiny, key: Bytes, n: usize) !void {
        try t.add(try fmt(t.a, "{s}.weight", .{key}), "I32", &.{ n, 26 }, 0);
        try t.add(try fmt(t.a, "{s}.scales", .{key}), "F32", &.{ 1, n }, 0.003);
    }
    fn write(t: *Tiny, dir: std.Io.Dir) !void {
        const json =
            \\{"sushi_mistral5_pack":{"expert_format":"pair1","trunk_codec":"fast6_g1","output_codec":"fast6_g1","embedding_codec":"fast6_g1"},"dim":128,"n_layers":4,"vocab_size":16,"n_heads":1,"n_kv_heads":1,"head_dim":128,"hidden_dim":128,"norm_eps":0.00001,"hybrid_layer_pattern":"M-*E","squared_relu_tanh_clamp_scale":16,
            \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
            \\"gdp":{"n_qk_heads":1,"n_v_heads":1,"qk_head_dim":128,"v_head_dim":128,"conv_kernel_size":4,"num_householder":2},
            \\"dsa":{"n_heads":1,"head_dim":128,"topk":2,"norm_eps":0.000001,"fp8_indexer":true,"fp8_kv_cache":true},
            \\"moe":{"num_experts":3,"num_experts_per_tok":2,"expert_latent_dim":128,"routed_scale":1.5,"expert_hidden_dim":128,"num_shared_experts":1,"router_bias_space":"score"}}
        ;
        try dir.writeFile(testing.io, .{ .sub_path = "params.json", .data = json });
        try t.dense("tok_embeddings", 16);
        try t.dense("output", 16);
        try t.add("norm.weight", "BF16", &.{128}, 1);
        try t.add("wide_residual_readout.read_logit", "F32", &.{3}, 0);
        for ([_]Bytes{ "layers.0.attention", "layers.1.ffn", "layers.2.attention", "layers.2.ffn" }) |p| {
            try t.add(try fmt(t.a, "{s}_norm.weight", .{p}), "BF16", &.{128}, 1);
            for ([_]Bytes{ "reader.read_logit", "writer.write_logit", "writer.discount.retention_logit" }) |s| try t.add(try fmt(t.a, "{s}_connection.{s}", .{ p, s }), "BF16", &.{3}, 0);
        }
        for ([_]Bytes{
            "wq",
            "wk",
            "wv",
            "wo_gate",
            "w_decay",
            "w_beta",
            "wo",
        }, [_]usize{
            128,
            256,
            256,
            128,
            1,
            2,
            128,
        }) |s, n| try t.dense(try fmt(t.a, "layers.0.attention.{s}", .{s}), n);
        for ([_]Bytes{ "q", "k", "v" }, [_]usize{ 128, 256, 256 }) |s, n| try t.add(try fmt(t.a, "layers.0.attention.{s}_conv1d.weight", .{s}), "BF16", &.{ n, 4 }, 0.4);
        for ([_]Bytes{ "A_log", "dt_bias" }) |s| try t.add(try fmt(t.a, "layers.0.attention.decay.{s}", .{s}), "F32", &.{1}, 0);
        for ([_]Bytes{
            "0.attention.o_norm",
            "2.shortcut_moe_pre_norm",
            "2.routed_expert_norm",
            "2.attention.indexer.k_norm",
            "2.attention.indexer.q_input_norm",
        }) |s| try t.add(try fmt(t.a, "layers.{s}.weight", .{s}), "BF16", &.{128}, 1);
        for ([_]Bytes{
            "1.ffn.ffn.w1",
            "1.ffn.ffn.w2",
            "2.attention.wq",
            "2.attention.wk",
            "2.attention.wv",
            "2.attention.wo",
            "2.attention.indexer.wq_b",
            "2.routed_expert_down_proj",
            "2.routed_expert_up_proj",
            "2.shared_experts.w1",
            "2.shared_experts.w2",
        }) |s| try t.dense(try fmt(t.a, "layers.{s}", .{s}), 128);
        for ([_]Bytes{ "k_norm", "q_input_norm" }) |s| try t.add(try fmt(t.a, "layers.2.attention.indexer.{s}.bias", .{s}), "BF16", &.{128}, 0);
        try t.add("layers.2.attention.indexer.wk.weight", "BF16", &.{ 128, 128 }, 0);
        try t.add("layers.2.attention.indexer.weights_proj.weight", "BF16", &.{ 1, 128 }, 0);
        try t.add("layers.2.shortcut_moe_reader.read_logit", "F32", &.{3}, 0);
        try t.add("layers.2.gate.weight", "BF16", &.{ 3, 128 }, 0);
        try t.add("layers.2.router_biases", "F32", &.{3}, 0);
        try t.add("layers.2.experts.pair1_meta", "U32", &.{ 1, 4 }, 0);
        for ([_]usize{ 36, 28 }, 1..) |rate, j| {
            try t.add(try fmt(t.a, "layers.2.experts.g0.w{d}.trellis_pm", .{j}), "U16", &.{ 3, 4, 8, 2, rate }, 0);
            for ([_]Bytes{ "suh", "svh" }, [_]f32{ 1, 0.1 }) |s, v| try t.add(try fmt(t.a, "layers.2.experts.g0.w{d}.{s}", .{ j, s }), "F16", &.{ 3, 128 }, v);
        }
        try t.sb.flush(testing.io, dir, "tiny.safetensors", &.{});
        try dir.writeFile(testing.io, .{ .sub_path = "consolidated.safetensors.index.json", .data = try std.json.Stringify.valueAlloc(t.a, .{ .weight_map = t.map }, .{}) });
    }
};

test "tune_gpu: M5 checkpointed PAIR1 gradient parity" {
    try metal.requireGpu();
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 2,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };
    const batch = types.BatchView{
        .tokens = &.{ 1, 3, 7 },
        .teacher_top_bf16 = &@as([384]u16, @splat(0x3e80)),
        .batch_size = 1,
        .seq_len = 3,
        .hidden_dim = 128,
    };
    const ref = try open(a, testing.io, &cfg);
    defer ref.deinit();
    var gpu_cfg = cfg;
    gpu_cfg.force_cpu = false;
    const gpu = try open(a, testing.io, &gpu_cfg);
    defer gpu.deinit();
    const p = try ref.initParams(a);
    defer types.freeParamBufs(a, p);
    const expected = try ref.initParams(a);
    defer types.freeParamBufs(a, expected);
    const actual = try gpu.initParams(a);
    defer types.freeParamBufs(a, actual);
    try testing.expect(gpu.gpuOps() != null);
    try gpu.initParamsInto(actual);
    const gpu_m = model(gpu.ptr);
    const cpu_loss = try ref.forwardLossAndGrads(p, batch, 2, 64, expected);
    // 1. Verify FP32 GPU-resident CmdStream tape matches CPU FP32 reference to 1e-3.
    const orig_nax = gpu_m.use_nax;
    gpu_m.use_nax = false;
    const fp32_gpu_loss = try gpu.forwardLossAndGrads(p, batch, 2, 64, actual);
    try testing.expectApproxEqRel(cpu_loss.mean_kl, fp32_gpu_loss.mean_kl, 1e-3);
    for (expected, actual, 0..) |x, y, i| {
        var delta: f64 = 0;
        var norm2: f64 = 0;
        for (x.data, y.data) |u, v| {
            try testing.expect(std.math.isFinite(v));
            const diff = @as(f64, u) - v;
            delta += diff * diff;
            norm2 += @as(f64, u) * u;
        }
        if (!(delta <= 1e-6 * @max(norm2, 1e-12))) {
            std.debug.print("M5 FP32-GPU parameter {d} relative L2 {d}\n", .{ i, @sqrt(delta / @max(norm2, 1e-12)) });
            return error.GradientMismatch;
        }
    }
    // 2. Verify Metal 4 NAX BF16 fused path matches FP32 reference (KL < 5e-3, 0 non-finite grads;
    // Tiny uses fp8_kv_cache=true whose 3-bit mantissa step boundaries amplify 0.2% BF16 shifts to ~3.7% grad L2).
    gpu_m.use_nax = orig_nax;
    if (orig_nax) {
        const nax_loss = try gpu.forwardLossAndGrads(p, batch, 2, 64, actual);
        try testing.expectApproxEqRel(cpu_loss.mean_kl, nax_loss.mean_kl, 5e-3);
        var total_delta: f64 = 0;
        var total_norm2: f64 = 0;
        for (expected, actual) |x, y| {
            for (x.data, y.data) |u, v| {
                try testing.expect(std.math.isFinite(v));
                const diff = @as(f64, u) - v;
                total_delta += diff * diff;
                total_norm2 += @as(f64, u) * u;
            }
        }
        const global_rel = @sqrt(total_delta / @max(total_norm2, 1e-12));
        if (!(global_rel <= 5e-2)) {
            std.debug.print("M5 NAX global gradient relative L2 {d}\n", .{global_rel});
            return error.GradientMismatch;
        }
    }
}

test "tune_host: M5 GDP dense and sparse PAIR1 checkpointed KL" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 2,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };
    {
        var only = cfg;
        only.groups = try types.GroupMask.parse("gb");
        only.trunk_lr = 0;
        const group = try open(a, testing.io, &only);
        defer group.deinit();
        try testing.expectEqual(1, group.paramSpecs().len);
        try testing.expectEqual(types.ParamGroup.group_scales, group.paramSpecs()[0].group);
        const params = try group.initParams(a);
        defer types.freeParamBufs(a, params);
        try testing.expectEqual(1, params[0].data[0]);
        params[0].data[0] = 1.5;
        const weights = try optim.coverageWeights(a, &.{ 0, 0, 0, 0, 2, 6 }, 1, 2);
        defer a.free(weights);
        try group.setCoverageWeights(weights);
        const folded = try group.buildStoredPatches(a, params);
        defer types.freeOwnedPatches(a, folded);
        try testing.expectEqual(2, folded.len);
        for (folded) |patch| {
            try testing.expect(std.mem.endsWith(u8, patch.tensor_name, ".svh"));
            const values = std.mem.bytesAsSlice(f16, patch.bytes);
            try testing.expectEqual(@as(f16, 0.1), values[0]);
            try testing.expectEqual(@as(f16, @floatCast(@as(f32, @as(f16, 0.1)) * 1.25)), values[128]);
        }
    }
    const ad = for (@import("tune_trainer.zig").arch_registry) |entry| {
        if (entry.arch == .mistral5) break try entry.open(a, testing.io, &cfg);
    } else return error.MissingAdapter;
    defer ad.deinit();
    try testing.expectEqual(2, ad.numLayers());
    const p = try ad.initParams(a);
    defer types.freeParamBufs(a, p);
    const g = try ad.initParams(a);
    defer types.freeParamBufs(a, g);
    const batch = types.BatchView{
        .tokens = &.{ 1, 3, 7 },
        .teacher_top_bf16 = &@as([384]u16, @splat(0x3e80)),
        .batch_size = 1,
        .seq_len = 3,
        .hidden_dim = 128,
    };
    const plan = types.PlanRef{ .ptr = &batch, .loadBatch = Window.load, .windowCount = Window.count, .windowTokens = Window.length };
    var cov = try ad.coveragePass(plan, &.{0}, 3, 1);
    defer cov.deinit(a);
    try testing.expectEqualSlices(u64, &.{ 0, 0, 0 }, cov.counts[0..3]);
    try testing.expectEqual(6, cov.counts[3] + cov.counts[4] + cov.counts[5]);
    try expectError(error.InvalidCoverage, ad.setCoverageWeights(&.{ 0, 0, 0, 1, std.math.nan(f32), 1 }));
    const keep = try optim.coverageWeights(a, cov.counts, cfg.min_expert_tokens, cfg.soft_coverage_tau);
    defer a.free(keep);
    try ad.setCoverageWeights(keep);
    var opt = try optim.Optimizer.init(a, ad.paramSpecs(), 0);
    defer opt.deinit();
    var checked = false;
    var prev = std.math.inf(f64);
    for (0..2) |step| {
        const loss = (try ad.forwardLossAndGrads(p, batch, 2, 64, g)).mean_kl;
        try testing.expect(loss > 0 and loss < prev);
        if (step == 0) try testing.expectApproxEqAbs(cov.train_kl, loss, 1e-6);
        prev = loss;
        var seen: [6]bool = @splat(false);
        for (g, ad.paramSpecs(), 0..) |grad, s, i| {
            var best: usize = 0;
            for (grad.data, 0..) |v, j| {
                try testing.expect(std.math.isFinite(v));
                if (@abs(v) > @abs(grad.data[best])) best = j;
            }
            if (grad.data[best] != 0) seen[@backingInt(s.group)] = true;
            if (step == 0 and eq(s.key, "norm.weight")) {
                checked = true;
                const v = &p[i].data[best];
                v.* = 0.125;
                const hi = (try runBatch(model(ad.ptr), p, batch, 2, 0, null, null)).mean_kl;
                v.* = -0.125;
                const lo = (try runBatch(model(ad.ptr), p, batch, 2, 0, null, null)).mean_kl;
                v.* = 0;
                try testing.expectApproxEqRel(@as(f64, grad.data[best]), (hi - lo) / 0.25, 0.04);
            }
        }
        for (seen) |ok| try testing.expect(ok);
        try testing.expect(opt.applyStep(p, g, &cfg, 1).applied);
    }
    try testing.expect(checked);
    const final = try ad.evalLoss(p, plan, &.{&.{0}}, cfg.head_chunk);
    try testing.expect(final.mean() < prev);
    try testing.expectEqual(3, final.n_tokens);
    var pair = batch;
    pair.batch_size = 2;
    pair.tokens = &.{ 1, 3, 7, 1, 3, 7 };
    pair.teacher_top_bf16 = &@as([768]u16, @splat(0x3e80));
    const scaled = try ad.initParams(a);
    defer types.freeParamBufs(a, scaled);
    _ = try ad.forwardLossAndGrads(p, batch, 3, 64, scaled);
    const doubled = try ad.forwardLossAndGrads(p, pair, 3, 0, g);
    for (g, scaled) |twice, once| {
        for (twice.data, once.data) |v, expected| try testing.expectApproxEqAbs(expected, v, 1e-6 * @max(1, @abs(expected)));
    }
    try testing.expectApproxEqAbs(final.mean(), doubled.mean_kl, 1e-6);
    var scalar: ?usize = null;
    for (ad.paramSpecs(), 0..) |spec, i| {
        if (spec.group == .group_scales) {
            scalar = i;
            p[i].data[0] = 1.25;
        }
        if (spec.group == .experts) @memset(p[i].data, 0.125);
    }
    try ad.setCoverageWeights(&.{ 0, 0, 0, 0, 1, 1 });
    const patches = try ad.buildStoredPatches(a, p);
    defer types.freeOwnedPatches(a, patches);
    var folded: usize = 0;
    for (patches) |patch| {
        try testing.expect(!std.mem.endsWith(u8, patch.tensor_name, ".trellis_pm"));
        const entry = model(ad.ptr).src.entries.get(patch.tensor_name).?;
        try testing.expect(!eq(entry.desc.dtype, "I32"));
        try testing.expectEqual(try entry.desc.size(), patch.bytes.len);
        if (std.mem.endsWith(u8, patch.tensor_name, ".svh")) {
            const values = std.mem.bytesAsSlice(f16, patch.bytes);
            try testing.expectEqual(@as(f16, 0.1), values[0]);
            try testing.expectEqual(@as(f16, @floatCast(@as(f32, @as(f16, 0.1)) * 1.25 * 1.125)), values[128]);
            folded += 1;
        }
    }
    try testing.expectEqual(2, folded);
    p[scalar.?].data[0] = std.math.nan(f32);
    try expectError(error.NonFiniteParameter, ad.buildStoredPatches(a, p));
    p[scalar.?].data[0] = -1;
    try expectError(error.FoldSignOrZeroCorrupt, ad.buildStoredPatches(a, p));
}

test "tune_host: M5 FAST6 gather reverses the global signed rotation" {
    var rng = std.Random.DefaultPrng.init(16);
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = rng.random().floatNorm(f32);
    var codes: [m5.Fast6.wordsForK(256)]u32 = undefined;
    var scratch: [2][128]f32 = undefined;
    const sc = try wire.encodeFast6G1(&x, &codes, &scratch);
    const w = Linear{
        .n = 1,
        .k = 256,
        .codes = .{ .name = "w", .dt = "I32", .raw = std.mem.asBytes(&codes), .shape = &.{ 1, codes.len } },
        .sc = .{ .tensor = .{ .name = "s", .dt = "F32", .raw = std.mem.asBytes(&sc), .shape = &.{ 1, 1 } } },
    };
    var y: [256]f32 = undefined;
    const ops = m5.Ops{ .allocator = testing.allocator, .force_cpu = true };
    const weights = fast(w, &.{sc});
    try gather(ops, weights, &.{0}, &y);
    axpy(&y, &x, -1);
    try testing.expect(dot(&y, &y) < 0.001 * dot(&x, &x));
    try expectError(error.InvalidToken, gather(ops, weights, &.{1}, &y));
}

test "tune_host: M5 Nano and Flash checkpoint geometry" {
    const fixtures = @import("mlx_host").mistral5_fixtures;
    for ([_]Bytes{ fixtures.config, fixtures.flash_config }, [_]usize{ 40, 52 }, [_]usize{ 768, 1536 }) |json, blocks, latent| {
        const parsed = try std.json.parseFromSlice(Config, testing.allocator, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        var c = parsed.value;
        try c.check();
        const pattern = c.hybrid_layer_pattern;
        try testing.expectEqual(blocks, std.mem.countScalar(u8, pattern, 'M') + std.mem.countScalar(u8, pattern, '*'));
        try testing.expectEqual(latent, c.moe.expert_latent_dim);
        c.n_layers = blocks;
        try expectError(error.InvalidHybridPattern, c.check());
    }
}

test "tune_host: M5 super-batch K=4 parity vs K=1 single-window and CkptPool reuse" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 4,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
        .resident_codes_gb = 0, // exercises streaming_codes path too
    };
    const ad = try open(a, testing.io, &cfg);
    defer ad.deinit();
    const m = model(ad.ptr);
    try testing.expect(m.plan.streaming_codes);
    const p = try ad.initParams(a);
    defer types.freeParamBufs(a, p);
    const g_k1 = try ad.initParams(a);
    defer types.freeParamBufs(a, g_k1);
    for (g_k1) |v| @memset(v.data, 0);
    const g_tmp = try ad.initParams(a);
    defer types.freeParamBufs(a, g_tmp);
    const g_k4 = try ad.initParams(a);
    defer types.freeParamBufs(a, g_k4);

    // 4 distinct windows of length 4 (> dsa.topk=2, exercising DSA indexer + GDP conv/recurrence boundaries).
    const win_len: usize = 4;
    const k_windows: usize = 4;
    const tokens = [_]u32{
        1,  2,  3,  4,
        5,  6,  7,  8,
        9,  10, 11, 12,
        13, 14, 15, 0,
    };
    var teacher: [k_windows * win_len * 128]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(99);
    for (&teacher) |*v| v.* = wire.bf((rng.random().float(f32) - 0.5) * 0.5);

    // Reference: run each window individually (K=1) and average loss + gradients.
    var ref_kl_sum: f64 = 0;
    for (0..k_windows) |w| {
        const sub = types.BatchView{
            .batch_size = 1,
            .seq_len = win_len,
            .tokens = tokens[w * win_len ..][0..win_len],
            .teacher_top_bf16 = teacher[w * win_len * 128 ..][0 .. win_len * 128],
            .hidden_dim = 128,
        };
        const step = try ad.forwardLossAndGrads(p, sub, 4, 0, g_tmp);
        ref_kl_sum += step.mean_kl * @as(f64, @floatFromInt(step.n_tokens));
        for (g_k1, g_tmp) |acc, cur| {
            for (acc.data, cur.data) |*dst, src| dst.* += src / @as(f32, @floatFromInt(k_windows));
        }
    }
    const ref_mean_kl = ref_kl_sum / @as(f64, @floatFromInt(k_windows * win_len));

    // Super-batched: all K=4 windows together in one super-batch.
    const super_batch = types.BatchView{
        .batch_size = k_windows,
        .seq_len = win_len,
        .tokens = &tokens,
        .teacher_top_bf16 = &teacher,
        .hidden_dim = 128,
    };
    try testing.expectEqual(@as(usize, k_windows), m.plan.superBatchWindows(win_len, k_windows));
    const super_step = try ad.forwardLossAndGrads(p, super_batch, 4, 0, g_k4);
    try testing.expectApproxEqAbs(ref_mean_kl, super_step.mean_kl, 1e-6);
    for (g_k1, g_k4) |expected, actual| {
        for (expected.data, actual.data) |e_val, a_val| {
            try testing.expectApproxEqAbs(e_val, a_val, 1e-5 * @max(@as(f32, 1.0), @abs(e_val)));
        }
    }

    // Verify persistent CkptPool reuse: repeated steps must do ZERO new allocations.
    const allocs_after_first = m.ckpt.alloc_count;
    try testing.expect(allocs_after_first > 0);
    for (0..3) |_| {
        _ = try ad.forwardLossAndGrads(p, super_batch, 4, 64, g_tmp);
    }
    try testing.expectEqual(allocs_after_first, m.ckpt.alloc_count);

    // Also verify GDP state recompute path (used when K * window_state > 4 GiB, e.g. Flash 422B) has exact parity.
    const saved_gdp_bpt = m.plan.gdp_state_bytes_per_token;
    m.plan.gdp_state_bytes_per_token = default_gdp_state_budget_bytes;
    defer m.plan.gdp_state_bytes_per_token = saved_gdp_bpt;
    try testing.expect(m.plan.recomputeGdpState(k_windows, win_len));
    m.last_gdp_recompute_allocs = 0;
    const recompute_step = try ad.forwardLossAndGrads(p, super_batch, 4, 0, g_tmp);
    try testing.expectEqual(@as(usize, 1), m.last_gdp_recompute_allocs);
    try testing.expectApproxEqAbs(ref_mean_kl, recompute_step.mean_kl, 1e-6);
    for (g_k1, g_tmp) |expected, actual| {
        for (expected.data, actual.data) |e_val, a_val| {
            try testing.expectApproxEqAbs(e_val, a_val, 1e-5 * @max(@as(f32, 1.0), @abs(e_val)));
        }
    }

    // Also verify forced K=1 GDP recomputation reuses a single scratch buffer and matches K=1 exactly.
    try testing.expect(m.plan.recomputeGdpState(1, win_len));
    const single_sub = types.BatchView{
        .batch_size = 1,
        .seq_len = win_len,
        .tokens = tokens[0..win_len],
        .teacher_top_bf16 = teacher[0 .. win_len * 128],
        .hidden_dim = 128,
    };
    const g_k1_ref = try ad.initParams(a);
    defer types.freeParamBufs(a, g_k1_ref);
    m.plan.gdp_state_bytes_per_token = saved_gdp_bpt;
    const k1_ref_step = try ad.forwardLossAndGrads(p, single_sub, 4, 0, g_k1_ref);
    m.plan.gdp_state_bytes_per_token = default_gdp_state_budget_bytes + 1;
    m.last_gdp_recompute_allocs = 0;
    const k1_rec_step = try ad.forwardLossAndGrads(p, single_sub, 4, 0, g_tmp);
    try testing.expectEqual(@as(usize, 1), m.last_gdp_recompute_allocs);
    try testing.expectApproxEqAbs(k1_ref_step.mean_kl, k1_rec_step.mean_kl, 1e-6);
    for (g_k1_ref, g_tmp) |expected, actual| {
        for (expected.data, actual.data) |e_val, a_val| {
            try testing.expectApproxEqAbs(e_val, a_val, 1e-6 * @max(@as(f32, 1.0), @abs(e_val)));
        }
    }

    // Verify CkptPool admission boundary rejects oversized single training windows cleanly.
    const saved_ckpt_budget = m.plan.ckpt_budget_bytes;
    defer m.plan.ckpt_budget_bytes = saved_ckpt_budget;
    m.plan.ckpt_budget_bytes = win_len * m.plan.ckpt_bytes_per_token - 1;
    if (ad.forwardLossAndGrads(p, single_sub, 4, 0, g_tmp)) |_| {
        return error.ExpectedWindowBudgetError;
    } else |err| {
        try testing.expectEqual(error.WindowExceedsMemoryBudget, err);
    }
    // Exact boundary must succeed.
    m.plan.ckpt_budget_bytes = win_len * m.plan.ckpt_bytes_per_token;
    _ = try ad.forwardLossAndGrads(p, single_sub, 4, 0, g_tmp);
}

test "tune_host: M5 CkptPool enforces budget across long eval and short train transitions" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 4,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };

    const long_tok: usize = 9;
    const short_tok: usize = 3;
    var long_ids: [long_tok]u32 = undefined;
    for (&long_ids, 0..) |*id, i| id.* = @intCast((i % 15) + 1);
    var long_teacher: [long_tok * 128]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(31415);
    for (&long_teacher) |*v| v.* = wire.bf((rng.random().float(f32) - 0.5) * 0.5);

    const long_eval_batch = types.BatchView{
        .batch_size = 1,
        .seq_len = long_tok,
        .tokens = &long_ids,
        .teacher_top_bf16 = &long_teacher,
        .hidden_dim = 128,
    };
    const short_train_batch = types.BatchView{
        .batch_size = 1,
        .seq_len = short_tok,
        .tokens = long_ids[0..short_tok],
        .teacher_top_bf16 = long_teacher[0 .. short_tok * 128],
        .hidden_dim = 128,
    };

    // Case 1: long eval -> short train with tight budget (fits 12-tok eval OR 3-tok train, never 12-tok train).
    {
        const ad = try open(a, testing.io, &cfg);
        defer ad.deinit();
        const m = model(ad.ptr);
        const budget = short_tok * m.plan.ckpt_bytes_per_token;
        // Sanity check: long eval fits in budget, while long train would exceed budget.
        try testing.expect(try CkptPool.evalBytesFor(m.c, long_tok) <= budget);
        try testing.expect(long_tok * m.plan.ckpt_bytes_per_token > budget);
        m.plan.ckpt_budget_bytes = budget;

        const p = try ad.initParams(a);
        defer types.freeParamBufs(a, p);
        const g = try ad.initParams(a);
        defer types.freeParamBufs(a, g);

        _ = try runBatch(m, p, long_eval_batch, 4, 0, null, null);
        try testing.expect(m.ckpt.allocatedBytes() <= budget);
        try testing.expectEqual(@as(usize, 0), m.ckpt.trainAllocatedBytes());

        _ = try ad.forwardLossAndGrads(p, short_train_batch, 4, 0, g);
        try testing.expect(m.ckpt.allocatedBytes() <= budget);
        try testing.expectEqual(short_tok, m.ckpt.train_cap_tokens);

        // Oversized training window must still be rejected cleanly without growing pool.
        const before_bytes = m.ckpt.allocatedBytes();
        try expectError(error.WindowExceedsMemoryBudget, ad.forwardLossAndGrads(p, long_eval_batch, 4, 0, g));
        try testing.expectEqual(before_bytes, m.ckpt.allocatedBytes());
    }

    // Case 2: short train -> long eval with the same tight budget.
    {
        const ad = try open(a, testing.io, &cfg);
        defer ad.deinit();
        const m = model(ad.ptr);
        const budget = short_tok * m.plan.ckpt_bytes_per_token;
        m.plan.ckpt_budget_bytes = budget;

        const p = try ad.initParams(a);
        defer types.freeParamBufs(a, p);
        const g = try ad.initParams(a);
        defer types.freeParamBufs(a, g);

        _ = try ad.forwardLossAndGrads(p, short_train_batch, 4, 0, g);
        try testing.expect(m.ckpt.allocatedBytes() <= budget);
        try testing.expectEqual(short_tok, m.ckpt.train_cap_tokens);

        _ = try runBatch(m, p, long_eval_batch, 4, 0, null, null);
        try testing.expect(m.ckpt.allocatedBytes() <= budget);
        try testing.expectEqual(long_tok, m.ckpt.eval_cap_tokens);
        // Training slots must never be inflated to long_tok during eval.
        try testing.expect(m.ckpt.train_cap_tokens <= short_tok);
    }
}

test "tune_host: M5 CkptPool resize never exceeds budget during growth" {
    const BoundedAlloc = struct {
        child: A,
        limit: usize,
        live: usize = 0,
        peak: usize = 0,

        fn allocator(self: *@This()) A {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.live +| len > self.limit) return null;
            const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
            self.live += len;
            self.peak = @max(self.peak, self.live);
            return ptr;
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (new_len > memory.len and self.live - memory.len +| new_len > self.limit) return false;
            if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.live = self.live - memory.len + new_len;
            self.peak = @max(self.peak, self.live);
            return true;
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (new_len > memory.len and self.live - memory.len +| new_len > self.limit) return null;
            const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.live = self.live - memory.len + new_len;
            self.peak = @max(self.peak, self.live);
            return ptr;
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.child.rawFree(memory, alignment, ret_addr);
            self.live -= memory.len;
        }
    };

    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 4,
    };
    const ad = try open(a, testing.io, &cfg);
    defer ad.deinit();
    const m = model(ad.ptr);

    // 1. Eval growth (2 -> 4 tokens) with exact 4-token budget.
    const eval_budget = try CkptPool.evalBytesFor(m.c, 4);
    var eval_alloc = BoundedAlloc{ .child = a, .limit = eval_budget };
    var eval_pool: CkptPool = .{};
    defer eval_pool.deinit(eval_alloc.allocator());
    try eval_pool.ensure(eval_alloc.allocator(), m.layers, m.c, 2, false, false, eval_budget);
    try eval_pool.ensure(eval_alloc.allocator(), m.layers, m.c, 4, false, false, eval_budget);
    try testing.expect(eval_alloc.peak <= eval_budget);
    try testing.expectEqual(eval_alloc.live, eval_alloc.peak);

    // 2. Train growth (2 -> 4 tokens) with exact 4-token tensor budget + CkptSlot table overhead.
    const train_budget = try CkptPool.trainBytesFor(m.layers, m.c, 4, false);
    const slots_overhead = (m.layers.len + 1) * @sizeOf(CkptSlot);
    var train_alloc = BoundedAlloc{ .child = a, .limit = train_budget + slots_overhead };
    var train_pool: CkptPool = .{};
    defer train_pool.deinit(train_alloc.allocator());
    try train_pool.ensure(train_alloc.allocator(), m.layers, m.c, 2, true, false, train_budget);
    try train_pool.ensure(train_alloc.allocator(), m.layers, m.c, 4, true, false, train_budget);
    try testing.expect(train_alloc.peak <= train_budget + slots_overhead);
    try testing.expectEqual(train_alloc.live, train_alloc.peak);
}

test "tune_host: M5 ragged K=3 mixed-length super-batch parity vs 3x K=1" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 4,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };
    const ad = try open(a, testing.io, &cfg);
    defer ad.deinit();
    try testing.expect(ad.vtable.supports_ragged_batches);
    const p = try ad.initParams(a);
    defer types.freeParamBufs(a, p);
    const g_ref = try ad.initParams(a);
    defer types.freeParamBufs(a, g_ref);
    for (g_ref) |v| @memset(v.data, 0);
    const g_tmp = try ad.initParams(a);
    defer types.freeParamBufs(a, g_tmp);
    const g_rag = try ad.initParams(a);
    defer types.freeParamBufs(a, g_rag);

    // 3 mixed-length windows (3, 5, 4 tokens -> total 12, all > dsa.topk=2).
    const win_lens = [_]usize{ 3, 5, 4 };
    const total_tok: usize = 12;
    const tokens = [_]u32{
        1,  2,  3,
        4,  5,  6,
        7,  8,  9,
        10, 11, 12,
    };
    var teacher: [total_tok * 128]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(31415);
    for (&teacher) |*v| v.* = wire.bf((rng.random().float(f32) - 0.5) * 0.5);

    var ref_kl_sum: f64 = 0;
    var tok_off: usize = 0;
    for (win_lens) |wl| {
        const sub = types.BatchView{
            .batch_size = 1,
            .seq_len = wl,
            .tokens = tokens[tok_off..][0..wl],
            .teacher_top_bf16 = teacher[tok_off * 128 ..][0 .. wl * 128],
            .hidden_dim = 128,
        };
        const step = try ad.forwardLossAndGrads(p, sub, 4, 0, g_tmp);
        ref_kl_sum += step.mean_kl * @as(f64, @floatFromInt(wl));
        const w_frac = @as(f32, @floatFromInt(wl)) / @as(f32, @floatFromInt(total_tok));
        for (g_ref, g_tmp) |acc, cur| {
            for (acc.data, cur.data) |*dst, src| dst.* += src * w_frac;
        }
        tok_off += wl;
    }
    const ref_mean_kl = ref_kl_sum / @as(f64, @floatFromInt(total_tok));

    const rag_batch = types.BatchView{
        .batch_size = win_lens.len,
        .seq_len = 5,
        .tokens = &tokens,
        .teacher_top_bf16 = &teacher,
        .hidden_dim = 128,
        .win_lens = &win_lens,
    };
    const rag_step = try ad.forwardLossAndGrads(p, rag_batch, 4, 0, g_rag);
    try testing.expectApproxEqAbs(ref_mean_kl, rag_step.mean_kl, 1e-6);
    for (g_ref, g_rag) |expected, actual| {
        for (expected.data, actual.data) |e_val, a_val| {
            try testing.expectApproxEqAbs(e_val, a_val, 1e-5 * @max(@as(f32, 1.0), @abs(e_val)));
        }
    }
}

test "tune_host: M5 Flash 422B and Nano 95B MemoryPlan budget verification" {
    const fixtures = host.mistral5_fixtures;
    const flash_parsed = try std.json.parseFromSlice(Config, testing.allocator, fixtures.flash_config, .{ .ignore_unknown_fields = true });
    defer flash_parsed.deinit();
    const fc = flash_parsed.value;
    try fc.check();
    try testing.expectEqual(@as(usize, 5632), fc.dim);
    try testing.expectEqual(@as(usize, 1536), fc.moe.expert_latent_dim);
    try testing.expectEqual(@as(usize, 7168), fc.moe.expert_hidden_dim);
    try testing.expectEqual(@as(usize, 262144), fc.vocab_size);

    // 256 GB M5 Ultra (~218 GiB working set), ~112 GiB Flash STQ pack.
    const ws_256g: usize = 218 * GiB;
    const flash_pack: usize = 112 * GiB;
    const fp_auto = try MemoryPlan.init(fc, null, ws_256g, flash_pack, true);
    try testing.expectEqual(@as(usize, 52), fp_auto.n_blocks);
    try testing.expectEqual(@as(usize, 36), fp_auto.n_moe_layers);
    try testing.expect(!fp_auto.streaming_codes);
    // Super-batch caps Flash to ~4096-4517 tokens (K=4..7 for 617-tok windows) so ckpt <= 16 GiB.
    const flash_k = fp_auto.superBatchWindows(617, 13);
    try testing.expect(flash_k >= 4 and flash_k <= 8);
    try testing.expect(flash_k * 617 * fp_auto.ckpt_bytes_per_token <= default_ckpt_budget_bytes);
    try testing.expect(fp_auto.recomputeGdpState(flash_k, 617));

    // --resident-codes-gb 0 forces streaming mode cleanly.
    const fp_stream = try MemoryPlan.init(fc, 0, ws_256g, flash_pack, true);
    try testing.expect(fp_stream.streaming_codes);
    try testing.expectEqual(@as(usize, 0), fp_stream.resident_budget_bytes);

    // Nano 95B: fits full 8192-token super-batch (K=13 for 617-tok windows).
    const nano_parsed = try std.json.parseFromSlice(Config, testing.allocator, fixtures.config, .{ .ignore_unknown_fields = true });
    defer nano_parsed.deinit();
    const nc = nano_parsed.value;
    try nc.check();
    const np = try MemoryPlan.init(nc, null, ws_256g, 28 * GiB, true);
    try testing.expectEqual(@as(usize, 40), np.n_blocks);
    try testing.expectEqual(@as(usize, 28), np.n_moe_layers);
    try testing.expectEqual(@as(usize, 13), np.superBatchWindows(617, 13));
    try testing.expect(!np.recomputeGdpState(4, 617));
}

test "tune_gpu: M5 super-batch K=4 Metal parity vs K=1" {
    try metal.requireGpu();
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = false,
        .groups = try types.GroupMask.parse("ebnhgr"),
        .head_chunk = 4,
        .min_expert_tokens = 1,
        .norm_lr = 0.005,
        .trunk_lr = 0.001,
    };
    const ad = try open(a, testing.io, &cfg);
    defer ad.deinit();
    const m = model(ad.ptr);
    const p = try ad.initParams(a);
    defer types.freeParamBufs(a, p);
    const g_k1 = try ad.initParams(a);
    defer types.freeParamBufs(a, g_k1);
    for (g_k1) |v| @memset(v.data, 0);
    const g_tmp = try ad.initParams(a);
    defer types.freeParamBufs(a, g_tmp);
    const g_k4 = try ad.initParams(a);
    defer types.freeParamBufs(a, g_k4);

    const win_len: usize = 4;
    const k_windows: usize = 4;
    const tokens = [_]u32{
        1,  2,  3,  4,
        5,  6,  7,  8,
        9,  10, 11, 12,
        13, 14, 15, 0,
    };
    var teacher: [k_windows * win_len * 128]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(101);
    for (&teacher) |*v| v.* = wire.bf((rng.random().float(f32) - 0.5) * 0.5);

    var ref_kl_sum: f64 = 0;
    for (0..k_windows) |w| {
        const sub = types.BatchView{
            .batch_size = 1,
            .seq_len = win_len,
            .tokens = tokens[w * win_len ..][0..win_len],
            .teacher_top_bf16 = teacher[w * win_len * 128 ..][0 .. win_len * 128],
            .hidden_dim = 128,
        };
        const step = try ad.forwardLossAndGrads(p, sub, 4, 0, g_tmp);
        ref_kl_sum += step.mean_kl * @as(f64, @floatFromInt(step.n_tokens));
        for (g_k1, g_tmp) |acc, cur| {
            for (acc.data, cur.data) |*dst, src| dst.* += src / @as(f32, @floatFromInt(k_windows));
        }
    }
    const ref_mean_kl = ref_kl_sum / @as(f64, @floatFromInt(k_windows * win_len));

    const super_batch = types.BatchView{
        .batch_size = k_windows,
        .seq_len = win_len,
        .tokens = &tokens,
        .teacher_top_bf16 = &teacher,
        .hidden_dim = 128,
    };
    const super_step = try ad.forwardLossAndGrads(p, super_batch, 4, 0, g_k4);
    try testing.expectApproxEqRel(ref_mean_kl, super_step.mean_kl, 1e-4);
    for (g_k1, g_k4, 0..) |expected, actual, idx| {
        var delta: f64 = 0;
        var norm2: f64 = 0;
        for (expected.data, actual.data) |u, v| {
            const diff = @as(f64, u) - v;
            delta += diff * diff;
            norm2 += @as(f64, u) * u;
        }
        if (!(delta <= 1e-6 * @max(norm2, 1e-12))) {
            std.debug.print("M5 super-batch GPU param {d} relative L2 {d}\n", .{ idx, @sqrt(delta / @max(norm2, 1e-12)) });
            return error.GradientMismatch;
        }
    }
    const allocs_after = m.ckpt.alloc_count;
    _ = try ad.forwardLossAndGrads(p, super_batch, 4, 64, g_tmp);
    try testing.expectEqual(allocs_after, m.ckpt.alloc_count);
}

test "tune_gpu: M5 FP32 chunked KL head parity" {
    try metal.requireGpu();
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var path: [1024]u8 = undefined;
    const cfg = types.TuneConfig{
        .pack_dir = path[0..try td.dir.realPath(testing.io, &path)],
        .force_cpu = false,
        .groups = try types.GroupMask.parse("ebn"),
        .head_chunk = 8,
    };
    const ad = try open(a, testing.io, &cfg);
    defer ad.deinit();
    const m = model(ad.ptr);
    const rows: usize = 8;
    const dim = m.c.dim;
    const alloc = m.layerAllocator();
    const student = try alloc.alloc(f32, rows * dim);
    const teacher = try alloc.alloc(f32, rows * dim);
    const dx_cpu = try alloc.alloc(f32, rows * dim);
    const dx_gpu = try alloc.alloc(f32, rows * dim);
    var rng = std.Random.DefaultPrng.init(2026);
    for (student, teacher) |*s, *t_v| {
        s.* = (rng.random().float(f32) - 0.5) * 2.0;
        t_v.* = s.* + (rng.random().float(f32) - 0.5) * 0.5;
    }
    const w = fast(m.head, m.head_scales);
    const cpu_ops = m5.Ops{ .allocator = a, .force_cpu = true };
    const kl_cpu = (try cpu_ops.fast6G1ChunkedKlFwdBwd(w, student, teacher, 8, dx_cpu)).kl_sum;
    const kl_gpu = try Backend.chunkedKlHead(m, w, student, teacher, 8, dx_gpu);
    try testing.expectApproxEqRel(kl_cpu, kl_gpu, 1e-4);
    var d2: f64 = 0;
    var n2: f64 = 0;
    for (dx_cpu, dx_gpu) |u, v| {
        try testing.expect(std.math.isFinite(v));
        const diff = @as(f64, u) - v;
        d2 += diff * diff;
        n2 += @as(f64, u) * u;
    }
    try testing.expect(@sqrt(d2 / @max(n2, 1e-12)) <= 1e-4);
}
