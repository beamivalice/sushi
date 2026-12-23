//! Pure data-layout and leaf helper module for Step-5 (`step5_vl` / `step5`).
//!
//! Shared by BOTH `step5_forward.o` (`src/step5/forward_unit.zig`) and `step5.o`
//! (`src/step5/unit.zig`). Imports ONLY Tier-0/Tier-1 leaf modules — NEVER any forward
//! compute file (`step5_{embed,norm,rope,route,kv,expert_mv,index,attn,forward,vision,mtp,
//! stq,model,store,offload,layer_major}.zig`) and NEVER any upper serving/plan/prefix file
//! (`arch.zig`, `step5_{state,plan,sample_plan,encode_plan,sched,drafter,drafter_head,
//! prefix,media,load,contract,held,kld_capture}.zig`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx_pages = @import("../tensor_pages.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const kv_offload_types = @import("../kv_offload/types.zig");
const governor_mod = @import("../ssd_io_governor.zig");
const row_store = @import("../row_store.zig");
const pool_class = @import("../tensor/pool_class.zig");
const ssm_cache = @import("../ssm_cache.zig");
const expert_stream = @import("../expert_stream_types.zig");
const exl3 = @import("sushi_trellis");
const stq_bank = exl3.stq_bank;
const arch_seats = @import("../arch/prefix_controller.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
const tp_mod = @import("../tp_types.zig");
const unit_call = @import("../unit_call.zig");
const err_name = @import("../err_name.zig");
const step5_config = @import("step5_config.zig");
const step5_bill = @import("step5_bill.zig");

const Arr = api.Arr;
const none: Arr = .{ .ctx = null };

pub const max_layers = step5_config.max_layers;
pub const rows_grow_div: usize = 16;
pub const kv_group_size: u32 = 64;
pub const point_arrays: usize = 9;
pub const point_fields = .{ "k", "v", "k_scales", "k_biases", "v_scales", "v_biases", "summary", "pending_k", "pending_z" };
pub const point_slots: usize = step5_bill.point_slots;
pub const live_point_cap: usize = step5_bill.live_point_cap;
pub const max_state_arrays: usize = 12;

/// Maximum concurrent request slots joined in one tick (decoupled from the 32-row grouped verify ceiling).
pub const max_joined_slots: usize = 16;

/// Widest solo speculative verify window (pending `t1` + up to 3 MTP drafts).
pub const verify_rows_max: c_int = 4;

pub const mtp_max_layers: usize = 3;
pub const mtp_max_batch_slots: usize = max_joined_slots;
/// Maximum trailing prompt tokens primed into `MtpRequestState` after prefill (matches Step-5's 512 sliding window).
pub const mtp_prime_tail_max: usize = 512;

/// Query chunk size for chunked non-causal self-attention so peak score memory stays bounded.
pub const vision_attn_query_rows: u32 = 256;

pub const max_sparse_layers: usize = 64;
pub const max_slots_cap: usize = 32;
pub const max_tail_frames: usize = 8;
pub const default_keep_unsealed_tails: u8 = 2;

pub const SlabId = kv_offload_types.SlabId;
pub const OffloadRuntimeOpaque = opaque {};

pub const CaptureMode = struct {
    head_rows: bool = true,
    lean: bool = false,
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Maximum concurrent decode rows joined in one tick (32 with NAX matrix units, 8 on SIMD).
pub fn joinedRowsMax() c_int {
    return exl3.project_rows.rowsMax(.{ .exact = true, .wide = true });
}

/// Fair per-slot verify width budget for `slots` concurrent requests under `cap` joined rows and `drafts` MTP layers.
pub fn groupRows(drafts: usize, cap: usize, slots: usize) usize {
    if (drafts == 0 or slots < 2 or cap < slots) return 1;
    return @min(@min(drafts + 1, @as(usize, @intCast(verify_rows_max))), cap / slots);
}

/// Packed uint32 words per row of `hkv * head_dim` values at `bits` (`head_dim = 192`, `bits in {4, 6, 8}`).
pub fn packedWordsPerRow(hkv: usize, head_dim: usize, bits: u8) usize {
    return (hkv * head_dim * @as(usize, bits)) / 32;
}

/// Affine scale/bias groups per row (`head_dim = 192` -> `3 * hkv`).
pub fn groupsPerRow(hkv: usize, head_dim: usize) usize {
    return (hkv * head_dim) / kv_group_size;
}

/// Crop patch grid side for a vision tower of `base_grid = image_size / patch_size`:
/// `36` (`504x504` -> `81` tokens) on release (`52`), `base / 2` on tiny (`8 -> 4`), else `base`.
pub fn cropGrid(base_grid: u32) u32 {
    return if (base_grid >= 52) 36 else if (base_grid >= 4) base_grid / 2 else base_grid;
}

/// First `rows` rows of a 2D array `b` as a view (caller owns).
pub fn headRows(b: Arr, rows: usize, _: api.Stream) !Arr {
    const sh = api.getShape(b);
    return api.slice(b, &.{ 0, 0 }, &.{ ci(rows), sh[1] }, &.{ 1, 1 });
}

pub fn bufPoolBytes(a: ?Arr) u64 {
    const arr = a orelse return 0;
    if (arr.ctx == null) return 0;
    return pool_class.poolBytes(@intCast(ssm_cache.arrayBytes(arr)));
}

pub fn storePoolBytes(st: *const row_store.Store) u64 {
    var total: u64 = 0;
    for (st.bufs[0..st.n]) |b| {
        if (b.array.ctx != null) total +|= pool_class.poolBytes(@intCast(ssm_cache.arrayBytes(b.array)));
    }
    return total;
}

fn freeOpt(slot: *?Arr) void {
    if (slot.*) |a| {
        api.free(a);
        slot.* = null;
    }
}

// ── Offload Leaf Structs ─────────────────────────────────────────────────────────────────────────

pub const TailFrame = struct {
    page_id: u32 = 0,
    slab: SlabId = kv_offload_types.invalid_slab,
    /// `ev_gpu_step` sequence guaranteed to fire strictly AFTER `appendKvSlab` wrote this slab.
    write_seq: u64 = 0,
};

pub const TailTracker = struct {
    frames: [max_tail_frames]TailFrame = @splat(.{}),
    len: u8 = 0,

    pub fn find(self: *const TailTracker, page_id: u32) ?usize {
        for (0..self.len) |i| {
            if (self.frames[i].page_id == page_id) return i;
        }
        return null;
    }

    pub fn append(self: *TailTracker, frame: TailFrame) !void {
        if (self.len >= max_tail_frames) return error.Step5TailOverflow;
        self.frames[self.len] = frame;
        self.len += 1;
    }

    pub fn orderedRemove(self: *TailTracker, idx: usize) TailFrame {
        const out = self.frames[idx];
        var i = idx;
        while (i + 1 < self.len) : (i += 1) {
            self.frames[i] = self.frames[i + 1];
        }
        self.len -= 1;
        self.frames[self.len] = .{};
        return out;
    }
};

pub const RuntimeOptions = struct {
    cfg: step5_config.Config,
    kv_cfg: kv_quant.KVQuantConfig,
    geometry: kv_offload_types.PageGeometry,
    n_slabs: u32,
    max_slots: u8 = 4,
    max_pages: u32 = 16384,
    dir: []const u8,
    lru_headroom_slabs: u32 = 4,
    flush_watermark_percent: u8 = 75,
    verify_reads: bool = false,
    /// Maximum rows (sum of `T_i` across joined requests) resolved in a single window.
    max_window_rows: u32 = 16,
    /// Keep this many recent tail frames unsealed so rejected speculative drafts never write to SSD.
    keep_unsealed_tails: u8 = default_keep_unsealed_tails,
    w_max: usize = 16,
    gov: ?*governor_mod.Governor = null,
    /// When true, register the Cooler pass cap and external event callbacks.
    register_cooler_hooks: bool = true,
};

pub const OffloadEnvelopeInfo = struct {
    active: bool = false,
    page_bytes: u64 = 0,
    n_slabs: u32 = 0,
};

// ── KV / DSA State Layout (`step5_store`) ────────────────────────────────────────────────────────

/// Zero-copy view of raw quantized K/V cache backing buffers (`[cap, words]` U32 + `[cap, groups]` scales/biases).
pub const QuantKv = struct {
    k_q: Arr,
    k_s: Arr,
    k_b: ?Arr = null,
    v_q: Arr,
    v_s: Arr,
    v_b: ?Arr = null,
    n_kv: usize,
    hkv: usize,
    head_dim: usize,
    bits: u8,
    group_size: u32,
    scheme: kv_quant.Scheme = .affine,
};

pub const KvPair = struct { k: Arr, v: Arr };

pub const SlidingState = struct {
    window: usize = 0,
    hkv: usize = 0,
    head_dim: usize = 0,
    kv_cfg: kv_quant.KVQuantConfig = .dense,
    /// Total tokens appended so far (live tokens = `min(pos, window)`).
    pos: usize = 0,
    /// BF16 ring `[window, hkv * head_dim]` (used when `!kv_cfg.isQuant()`).
    k_bf16: ?Arr = null,
    v_bf16: ?Arr = null,
    /// Quantized rings `[window, ...]` (used when `kv_cfg.isQuant()`).
    k_q: ?Arr = null,
    k_s: ?Arr = null,
    k_b: ?Arr = null,
    v_q: ?Arr = null,
    v_s: ?Arr = null,
    v_b: ?Arr = null,

    pub const KvPair = @import("step5_types.zig").KvPair;

    pub fn init(window: usize, hkv: usize, head_dim: usize, kv_cfg: kv_quant.KVQuantConfig) SlidingState {
        return .{ .window = window, .hkv = hkv, .head_dim = head_dim, .kv_cfg = kv_cfg };
    }

    pub fn deinit(self: *SlidingState) void {
        inline for (.{ &self.k_bf16, &self.v_bf16, &self.k_q, &self.k_s, &self.k_b, &self.v_q, &self.v_s, &self.v_b }) |slot| {
            if (slot.*) |a| {
                api.free(a);
                slot.* = null;
            }
        }
        self.pos = 0;
    }

    pub fn empty(self: *SlidingState) void {
        self.pos = 0;
    }

    pub fn liveLen(self: *const SlidingState) usize {
        return @min(self.pos, self.window);
    }

    pub fn residentBytes(self: *const SlidingState) u64 {
        var total: u64 = 0;
        inline for (.{ self.k_bf16, self.v_bf16, self.k_q, self.k_s, self.k_b, self.v_q, self.v_s, self.v_b }) |b| {
            total +|= bufPoolBytes(b);
        }
        return total;
    }

    /// Pre-allocates ring buffers via `mlx_pages.ringBuffer` so forwards allocate zero state.
    pub fn reserve(self: *SlidingState, s: api.Stream) !void {
        if (self.kv_cfg.isQuant() and self.head_dim % self.kv_cfg.group_size != 0) return error.Step5KvWidthUnsupported;
        if (api.isStream(s) and api.engine.arenaActive()) {
            api.engine.setRefusal("step5_store.SlidingState.reserve: ring allocation refused during an active arena execution");
            return error.FixedBlocksHeld;
        }
        const owned = if (api.isStream(s)) api.engine.widePhase() else null;
        defer if (owned) |w| w.end();
        const cols = self.hkv * self.head_dim;
        if (!self.kv_cfg.isQuant()) {
            if (self.k_bf16 == null) self.k_bf16 = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(cols) }, .bfloat16, s)).array;
            if (self.v_bf16 == null) self.v_bf16 = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(cols) }, .bfloat16, s)).array;
        } else if (self.kv_cfg.scheme == .sym_i8) {
            const words = packedWordsPerRow(self.hkv, self.head_dim, 8);
            const groups = (self.hkv * self.head_dim) / self.kv_cfg.group_size;
            if (self.k_q == null) self.k_q = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(words) }, .uint32, s)).array;
            if (self.k_s == null) self.k_s = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(groups) }, .float16, s)).array;
            if (self.v_q == null) self.v_q = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(words) }, .uint32, s)).array;
            if (self.v_s == null) self.v_s = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(groups) }, .float16, s)).array;
        } else {
            const words = packedWordsPerRow(self.hkv, self.head_dim, self.kv_cfg.bits);
            const groups = groupsPerRow(self.hkv, self.head_dim);
            if (self.k_q == null) self.k_q = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(words) }, .uint32, s)).array;
            if (self.k_s == null) self.k_s = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(groups) }, .bfloat16, s)).array;
            if (self.k_b == null) self.k_b = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(groups) }, .bfloat16, s)).array;
            if (self.v_q == null) self.v_q = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(words) }, .uint32, s)).array;
            if (self.v_s == null) self.v_s = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(groups) }, .bfloat16, s)).array;
            if (self.v_b == null) self.v_b = (try mlx_pages.ringBuffer(&.{ ci(self.window), ci(groups) }, .bfloat16, s)).array;
        }
    }

    pub fn dropNonSole(self: *SlidingState) !void {
        inline for (.{ &self.k_bf16, &self.v_bf16, &self.k_q, &self.k_s, &self.k_b, &self.v_q, &self.v_s, &self.v_b }) |slot| {
            if (slot.*) |b| if (!try api.engine.sole(b)) {
                api.free(b);
                slot.* = null;
            };
        }
    }

    /// Oldest physical ring slot index (logical key 0 when the ring has wrapped).
    pub fn oldestSlot(self: *const SlidingState) usize {
        return if (self.pos > self.window) (self.pos % self.window) else 0;
    }

    /// Zero-copy view of the raw quantized ring buffers for in-kernel quantized attention (affine and sym_i8).
    pub fn rawQuantKv(self: *const SlidingState) ?QuantKv {
        const live = self.liveLen();
        if (!self.kv_cfg.isQuant() or live == 0) return null;
        return .{
            .k_q = self.k_q orelse return null,
            .k_s = self.k_s orelse return null,
            .k_b = if (self.kv_cfg.hasBiases()) (self.k_b orelse return null) else null,
            .v_q = self.v_q orelse return null,
            .v_s = self.v_s orelse return null,
            .v_b = if (self.kv_cfg.hasBiases()) (self.v_b orelse return null) else null,
            .n_kv = live,
            .hkv = self.hkv,
            .head_dim = self.head_dim,
            .bits = self.kv_cfg.bits,
            .group_size = self.kv_cfg.group_size,
            .scheme = self.kv_cfg.scheme,
        };
    }
};

pub const DsaOffload = struct {
    rt: *OffloadRuntimeOpaque,
    req_slot: u8,
    sparse_layer: u8,
    tails: TailTracker = .{},
};

pub const PreparedTails = struct {
    first_page: u32 = 0,
    n_pages: u8 = 0,
    phys: [max_tail_frames]i32 = @splat(-1),
};

pub const DsaState = struct {
    hkv: usize = 0,
    head_dim: usize = 0,
    proxy_dim: usize = 0,
    region_size: usize = 8,
    kv_cfg: kv_quant.KVQuantConfig = .dense,
    pos: usize = 0,
    /// BF16 KV store (2 parts: K, V `[cap, hkv * head_dim]`) when `!kv_cfg.isQuant()`.
    kv_bf16: ?row_store.Store = null,
    /// Quantized K and V stores (3 parts each: q, scales, biases) when `kv_cfg.isQuant()`.
    k_qstore: ?row_store.Store = null,
    v_qstore: ?row_store.Store = null,
    /// FP8 E4M3fn completed-region summary store (1 part: `[cap_regions, proxy_dim]` UINT8).
    summary: row_store.Store = undefined,
    summary_init: bool = false,
    /// Pre-allocated fixed backing blocks `[region_size, proxy_dim]` BF16 for ragged tail.
    pending_k_buf: ?Arr = null,
    pending_z_buf: ?Arr = null,
    pending_len: usize = 0,
    /// Optional SSD KV-offload attachment for sparse layers (when non-null, KV lives in `slab_pool`
    /// + SSD delta/kvp instead of `kv_bf16`/`k_qstore`/`v_qstore`).
    offload: ?DsaOffload = null,

    pub const KvPair = @import("step5_types.zig").KvPair;

    pub fn init(hkv: usize, head_dim: usize, proxy_dim: usize, region_size: usize, kv_cfg: kv_quant.KVQuantConfig) DsaState {
        var st: DsaState = .{
            .hkv = hkv,
            .head_dim = head_dim,
            .proxy_dim = proxy_dim,
            .region_size = region_size,
            .kv_cfg = kv_cfg,
            .summary = row_store.Store.init(&.{.{ .cols = proxy_dim, .dtype = .uint8 }}, rows_grow_div),
            .summary_init = true,
        };
        if (!kv_cfg.isQuant()) {
            const cols = hkv * head_dim;
            st.kv_bf16 = row_store.Store.init(&.{
                .{ .cols = cols, .dtype = .bfloat16 },
                .{ .cols = cols, .dtype = .bfloat16 },
            }, rows_grow_div);
        } else if (kv_cfg.scheme == .sym_i8) {
            const words = packedWordsPerRow(hkv, head_dim, 8);
            const groups = (hkv * head_dim) / kv_cfg.group_size;
            const parts = [_]row_store.Part{
                .{ .cols = words, .dtype = .uint32 },
                .{ .cols = groups, .dtype = .float16 },
            };
            st.k_qstore = row_store.Store.init(&parts, rows_grow_div);
            st.v_qstore = row_store.Store.init(&parts, rows_grow_div);
        } else {
            const words = packedWordsPerRow(hkv, head_dim, kv_cfg.bits);
            const groups = groupsPerRow(hkv, head_dim);
            const parts = [_]row_store.Part{
                .{ .cols = words, .dtype = .uint32 },
                .{ .cols = groups, .dtype = .bfloat16 },
                .{ .cols = groups, .dtype = .bfloat16 },
            };
            st.k_qstore = row_store.Store.init(&parts, rows_grow_div);
            st.v_qstore = row_store.Store.init(&parts, rows_grow_div);
        }
        return st;
    }

    pub fn detachOffload(self: *DsaState) void {
        if (self.offload != null) callCore("dsaDetachOffload", .{self});
    }

    pub fn deinit(self: *DsaState) void {
        self.detachOffload();
        if (self.kv_bf16) |*st| st.deinit();
        if (self.k_qstore) |*st| st.deinit();
        if (self.v_qstore) |*st| st.deinit();
        if (self.summary_init) self.summary.deinit();
        inline for (.{ &self.pending_k_buf, &self.pending_z_buf }) |slot| {
            if (slot.*) |a| {
                api.free(a);
                slot.* = null;
            }
        }
        self.pending_len = 0;
        self.pos = 0;
    }

    pub fn empty(self: *DsaState) void {
        if (self.offload != null) callCore("dsaEmptyOffload", .{self});
        if (self.kv_bf16) |*st| st.used = 0;
        if (self.k_qstore) |*st| st.used = 0;
        if (self.v_qstore) |*st| st.used = 0;
        if (self.summary_init) self.summary.used = 0;
        self.pending_len = 0;
        self.pos = 0;
    }

    pub fn completeRegions(self: *const DsaState) usize {
        return self.summary.used;
    }

    pub fn residentBytes(self: *const DsaState) u64 {
        var total: u64 = 0;
        if (self.kv_bf16) |*st| total +|= storePoolBytes(st);
        if (self.k_qstore) |*st| total +|= storePoolBytes(st);
        if (self.v_qstore) |*st| total +|= storePoolBytes(st);
        if (self.summary_init) total +|= storePoolBytes(&self.summary);
        total +|= bufPoolBytes(self.pending_k_buf);
        total +|= bufPoolBytes(self.pending_z_buf);
        return total;
    }

    pub fn storesExceed(self: *const DsaState, reach: usize, s: api.Stream) bool {
        const kv_bound = row_store.capBound(reach, rows_grow_div);
        if (self.kv_bf16) |st| if (st.cap > 0 and !st.fitsBill(kv_bound, s)) return true;
        if (self.k_qstore) |st| if (st.cap > 0 and !st.fitsBill(kv_bound, s)) return true;
        if (self.v_qstore) |st| if (st.cap > 0 and !st.fitsBill(kv_bound, s)) return true;
        if (self.proxy_dim > 0 and self.region_size > 0 and self.summary_init) {
            const need_reg = reach / self.region_size;
            if (self.summary.cap > 0 and (need_reg == 0 or !self.summary.fitsBill(row_store.capBound(need_reg, rows_grow_div), s))) return true;
        }
        return false;
    }

    /// Pre-allocates growable KV + summary stores and fixed pending tail buffers for `reach` tokens.
    pub fn reserveFor(self: *DsaState, reach: usize, s: api.Stream) !void {
        if (self.kv_cfg.isQuant() and self.head_dim % self.kv_cfg.group_size != 0) return error.Step5KvWidthUnsupported;
        const owned = if (api.isStream(s)) api.engine.widePhase() else null;
        defer if (owned) |w| w.end();
        if (reach > 0) {
            const kv_bound = row_store.capBound(reach, rows_grow_div);
            if (self.kv_bf16) |*st| {
                if (st.cap == 0 or st.cap < reach or !st.fitsBill(kv_bound, s)) try st.reserveRows(reach, s);
            }
            if (self.k_qstore) |*st| {
                if (st.cap == 0 or st.cap < reach or !st.fitsBill(kv_bound, s)) try st.reserveRows(reach, s);
            }
            if (self.v_qstore) |*st| {
                if (st.cap == 0 or st.cap < reach or !st.fitsBill(kv_bound, s)) try st.reserveRows(reach, s);
            }
        }
        if (self.proxy_dim > 0 and self.region_size > 0) {
            const need_reg = reach / self.region_size;
            if (need_reg > 0) {
                const reg_bound = row_store.capBound(need_reg, rows_grow_div);
                if (self.summary.cap < need_reg or !self.summary.fitsBill(reg_bound, s)) try self.summary.reserveRows(need_reg, s);
            } else if (self.summary.cap > 0) {
                self.summary.deinit();
                self.summary = row_store.Store.init(&.{.{ .cols = self.proxy_dim, .dtype = .uint8 }}, rows_grow_div);
            }
            if (self.region_size > 1) {
                if (self.pending_k_buf == null) self.pending_k_buf = (try mlx_pages.ringBuffer(&.{ ci(self.region_size), ci(self.proxy_dim) }, .bfloat16, s)).array;
                if (self.pending_z_buf == null) self.pending_z_buf = (try mlx_pages.ringBuffer(&.{ ci(self.region_size), ci(self.proxy_dim) }, .bfloat16, s)).array;
            }
        }
    }

    pub fn dropNonSole(self: *DsaState) !void {
        inline for (.{ &self.kv_bf16, &self.k_qstore, &self.v_qstore }) |opt| {
            if (opt.*) |*st| {
                for (st.bufs[0..st.n]) |b| if (b.array.ctx != null and !try api.engine.sole(b.array)) {
                    st.deinit();
                    break;
                };
            }
        }
        if (self.summary_init) {
            for (self.summary.bufs[0..self.summary.n]) |b| if (b.array.ctx != null and !try api.engine.sole(b.array)) {
                self.summary.deinit();
                break;
            };
        }
        inline for (.{ &self.pending_k_buf, &self.pending_z_buf }) |slot| {
            if (slot.*) |b| if (!try api.engine.sole(b)) {
                api.free(b);
                slot.* = null;
            };
        }
    }

    pub fn trimTo(self: *DsaState, keep: usize, s: api.Stream) !void {
        const owned = if (api.isStream(s)) api.engine.widePhase() else null;
        defer if (owned) |w| w.end();
        const kv_billed = if (keep > 0) row_store.capBound(keep, rows_grow_div) else 0;
        if (self.kv_bf16) |*st| if (st.cap > 0 and !st.fitsBill(kv_billed, s)) try st.trim(s);
        if (self.k_qstore) |*st| if (st.cap > 0 and !st.fitsBill(kv_billed, s)) try st.trim(s);
        if (self.v_qstore) |*st| if (st.cap > 0 and !st.fitsBill(kv_billed, s)) try st.trim(s);
        if (self.proxy_dim > 0 and self.region_size > 0) {
            const reg_billed = if (keep / self.region_size > 0) row_store.capBound(keep / self.region_size, rows_grow_div) else 0;
            if (self.summary.cap > 0 and !self.summary.fitsBill(reg_billed, s)) try self.summary.trim(s);
        }
    }

    /// Zero-copy view of the raw quantized K/V backing buffers (`used = pos <= cap`) for in-kernel attention (affine and sym_i8).
    pub fn rawQuantKv(self: *const DsaState) ?QuantKv {
        if (!self.kv_cfg.isQuant() or self.pos == 0) return null;
        const ks = &(self.k_qstore orelse return null);
        const vs = &(self.v_qstore orelse return null);
        if (ks.cap < self.pos or vs.cap < self.pos) return null;
        return .{
            .k_q = ks.buf(0),
            .k_s = ks.buf(1),
            .k_b = if (self.kv_cfg.hasBiases()) ks.buf(2) else null,
            .v_q = vs.buf(0),
            .v_s = vs.buf(1),
            .v_b = if (self.kv_cfg.hasBiases()) vs.buf(2) else null,
            .n_kv = self.pos,
            .hkv = self.hkv,
            .head_dim = self.head_dim,
            .bits = self.kv_cfg.bits,
            .group_size = self.kv_cfg.group_size,
            .scheme = self.kv_cfg.scheme,
        };
    }
};

pub const LayerState = union(enum) {
    sliding: SlidingState,
    dsa: DsaState,

    pub fn deinit(self: *LayerState) void {
        switch (self.*) {
            .sliding => |*s| s.deinit(),
            .dsa => |*d| d.deinit(),
        }
    }

    pub fn empty(self: *LayerState) void {
        switch (self.*) {
            .sliding => |*s| s.empty(),
            .dsa => |*d| d.empty(),
        }
    }

    pub fn reserveFor(self: *LayerState, reach: usize, s: api.Stream) !void {
        switch (self.*) {
            .sliding => |*sl| try sl.reserve(s),
            .dsa => |*d| try d.reserveFor(reach, s),
        }
    }

    pub fn dropNonSole(self: *LayerState) !void {
        switch (self.*) {
            .sliding => |*sl| try sl.dropNonSole(),
            .dsa => |*d| try d.dropNonSole(),
        }
    }

    pub fn residentBytes(self: *const LayerState) u64 {
        return switch (self.*) {
            .sliding => |*sl| sl.residentBytes(),
            .dsa => |*d| d.residentBytes(),
        };
    }

    pub fn storesExceed(self: *const LayerState, reach: usize, s: api.Stream) bool {
        return switch (self.*) {
            .sliding => false,
            .dsa => |*d| d.storesExceed(reach, s),
        };
    }

    pub fn trimTo(self: *LayerState, keep: usize, s: api.Stream) !void {
        switch (self.*) {
            .sliding => {},
            .dsa => |*d| try d.trimTo(keep, s),
        }
    }
};

pub fn slidingBlocks(sl: *const SlidingState) [6]?Arr {
    if (!sl.kv_cfg.isQuant()) return .{ sl.k_bf16, sl.v_bf16, null, null, null, null };
    return .{ sl.k_q, sl.v_q, sl.k_s, sl.k_b, sl.v_s, sl.v_b };
}

pub fn slidingBlockPtrs(sl: *SlidingState) [6]*?Arr {
    if (!sl.kv_cfg.isQuant()) return .{ &sl.k_bf16, &sl.v_bf16, &sl.k_s, &sl.k_b, &sl.v_s, &sl.v_b };
    return .{ &sl.k_q, &sl.v_q, &sl.k_s, &sl.k_b, &sl.v_s, &sl.v_b };
}

pub fn stateArrays(st: *const LayerState, buf: *[max_state_arrays]Arr) []Arr {
    var n: usize = 0;
    switch (st.*) {
        .sliding => |*sl| {
            for (slidingBlocks(sl)) |opt| if (opt) |a| {
                buf[n] = a;
                n += 1;
            };
        },
        .dsa => |*d| {
            if (d.kv_bf16) |kv| for (kv.bufs[0..kv.n]) |b| if (b.array.ctx != null) {
                buf[n] = b.array;
                n += 1;
            };
            if (d.k_qstore) |ks| for (ks.bufs[0..ks.n]) |b| if (b.array.ctx != null) {
                buf[n] = b.array;
                n += 1;
            };
            if (d.v_qstore) |vs| for (vs.bufs[0..vs.n]) |b| if (b.array.ctx != null) {
                buf[n] = b.array;
                n += 1;
            };
            if (d.summary_init and d.summary.cap > 0 and d.summary.bufs[0].array.ctx != null) {
                buf[n] = d.summary.bufs[0].array;
                n += 1;
            }
            if (d.pending_k_buf) |a| {
                buf[n] = a;
                n += 1;
            }
            if (d.pending_z_buf) |a| {
                buf[n] = a;
                n += 1;
            }
        },
    }
    return buf[0..n];
}

// ── Trunk & Forward Weight Layout (`step5_forward`) ──────────────────────────────────────────────

pub const Quant = stq_bank.Quant;
pub const Bank = stq_bank.Bank;
pub const Lin = stq_bank.Lin;
pub const EmbedGather = stq_bank.EmbedGather;

pub const DenseMlp = struct {
    gate: Lin,
    up: Lin,
    down: Lin,
};

pub const Moe = struct {
    gate: Arr,
    router_bias: ?Arr = null,
    gate_proj: Arr,
    up_proj: Arr,
    down_proj: Arr,
    share: DenseMlp,
};

pub const Indexer = struct {
    q: Lin,
    q_norm: Arr,
    k: Lin,
    k_norm_w: Arr,
    k_norm_b: Arr,
    z: Lin,
    /// `sparse_indexer_w.weight` `[num_heads, hidden]` F32 (rounded to BF16 before linear per `kernel.py:1995`).
    w: Arr,
    /// Optional pre-cast BF16 copy of `w` (`[num_heads, hidden]` BF16) populated at load to avoid per-token casts.
    w_bf16: ?Arr = null,
};

pub const Attn = struct {
    /// Optional packed `[q_size + 2 * kv_size, hidden]` BF16 weight (assembled at load for dense BF16 layers).
    qkv: ?Arr = null,
    /// Optional packed `[2 * kv_size, hidden]` BF16 weight (assembled at load when `q` is STQ and `k`/`v` are BF16).
    kv_packed: ?Arr = null,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    g: ?Lin = null,
    q_norm: Arr,
    k_norm: Arr,
    indexer: ?Indexer = null,
};

pub const Ffn = union(enum) {
    dense: DenseMlp,
    moe: Moe,
};

pub const Layer = struct {
    idx: usize,
    input_norm: Arr,
    post_norm: Arr,
    attn: Attn,
    /// Precomputed `inv_freq` `[rotary_span / 2]` FP32 for attention Q/K RoPE.
    attn_inv_freq: Arr,
    /// Precomputed `inv_freq` `[rope_dim / 2]` FP32 for sparse indexer Q/K RoPE (when sparse).
    idx_inv_freq: ?Arr = null,
    ffn: Ffn,
};

/// Calibration tap points for `step5_layer_major.zig` (STQ/AWQ/Hessian capture).
pub const TapKind = enum(u8) {
    attn_in,
    o_in,
    ffn_in,
    shared_act,
    head_in,
};

pub const Tap = struct {
    ctx: *anyopaque,
    input: *const fn (ctx: *anyopaque, layer: usize, kind: TapKind, x: Arr) callconv(.c) err_name.CResult,
    routes: *const fn (ctx: *anyopaque, layer: usize, picks_ptr: [*]const u32, picks_len: usize, weights: Arr) callconv(.c) err_name.CResult,
    expert_act: *const fn (ctx: *anyopaque, layer: usize, act: Arr, experts_ptr: [*]const u32, experts_len: usize) callconv(.c) err_name.CResult,

    comptime {
        err_name.assertNoRawErrors(@This());
    }

    pub fn init(
        ctx: *anyopaque,
        comptime input_fn: anytype,
        comptime routes_fn: anytype,
        comptime expert_act_fn: anytype,
    ) Tap {
        const Wrap = struct {
            fn input(c: *anyopaque, layer: usize, kind: TapKind, x: Arr) callconv(.c) err_name.CResult {
                return err_name.CResult.from(input_fn(c, layer, kind, x));
            }
            fn routes(c: *anyopaque, layer: usize, picks_ptr: [*]const u32, picks_len: usize, weights: Arr) callconv(.c) err_name.CResult {
                return err_name.CResult.from(routes_fn(c, layer, picks_ptr[0..picks_len], weights));
            }
            fn expertAct(c: *anyopaque, layer: usize, act: Arr, experts_ptr: [*]const u32, experts_len: usize) callconv(.c) err_name.CResult {
                return err_name.CResult.from(expert_act_fn(c, layer, act, experts_ptr[0..experts_len]));
            }
        };
        return .{ .ctx = ctx, .input = Wrap.input, .routes = Wrap.routes, .expert_act = Wrap.expertAct };
    }

    pub inline fn callInput(self: *const Tap, layer: usize, kind: TapKind, x: Arr) !void {
        return self.input(self.ctx, layer, kind, x).unwrap();
    }

    pub inline fn callRoutes(self: *const Tap, layer: usize, picks: []const u32, weights: Arr) !void {
        return self.routes(self.ctx, layer, picks.ptr, picks.len, weights).unwrap();
    }

    pub inline fn callExpertAct(self: *const Tap, layer: usize, act: Arr, experts: []const u32) !void {
        return self.expert_act(self.ctx, layer, act, experts.ptr, experts.len).unwrap();
    }
};

pub const At = struct {
    tap: *const Tap,
    layer: usize,

    pub fn input(at: ?At, kind: TapKind, x: Arr) !void {
        if (at) |a| try a.tap.callInput(a.layer, kind, x);
    }
};

/// Optional per-layer debug captures for oracle verification (arrays owned by caller's `Ops` arena).
pub const LayerDebug = struct {
    /// Attention output before residual add `[T, hidden]` F32.
    attn_out: ?Arr = null,
    /// Feed-forward output before residual add `[T, hidden]` F32 (`mlp` or `moe + share_expert`).
    mlp_out: ?Arr = null,
    /// Post-layer FP32 residual `[T, hidden]` F32.
    layer_out: ?Arr = null,
    /// MoE router picks `[T, top_k]` U32.
    router_ids: ?Arr = null,
    /// MoE router weights `[T, top_k]` F32.
    router_weights: ?Arr = null,
    /// DSA completed FP8 E4M3fn summaries `[R_comp, 1, D_p]` U8.
    summary_fp8: ?Arr = null,
    /// DSA selected logical region IDs `[G, T, topk + 1]` I32 (`-1` padded, current region appended).
    topk_regions: ?Arr = null,
};

// ── Vision Tower Layout (`step5_vision`) ─────────────────────────────────────────────────────────

pub const VisionLin = struct {
    w: Arr,
    affine: ?struct { scales: Arr, biases: Arr, bits: u32, group: u32 } = null,
};

pub const VisionBlock = struct {
    ln1_w: Arr,
    ln1_b: Arr,
    in_proj: VisionLin,
    in_proj_b: Arr,
    out_proj: VisionLin,
    out_proj_b: Arr,
    ls1_gamma: ?Arr,
    ln2_w: Arr,
    ln2_b: Arr,
    c_fc: VisionLin,
    c_fc_b: Arr,
    c_proj: VisionLin,
    c_proj_b: Arr,
    ls2_gamma: ?Arr,
};

/// Optional debug stage captures for oracle verification (owned by caller's `Ops` arena).
pub const VisionStages = struct {
    ln_pre: ?Arr = null,
    blocks: []Arr = &.{},
    vision_out: ?Arr = null,
    /// `[B, 2*D, H1, W1]` NCHW (matching PyTorch `vit_downsampler1` output).
    down1_out: ?Arr = null,
    /// `[B, 4*D, H2, W2]` NCHW (matching PyTorch `vit_downsampler2` output).
    down2_out: ?Arr = null,
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    v: step5_config.VisionConfig,
    conv1_w: Arr,
    pos: ?Arr,
    class_embed: ?Arr,
    ln_pre_w: ?Arr,
    ln_pre_b: ?Arr,
    ln_post_w: ?Arr,
    ln_post_b: ?Arr,
    blocks: []VisionBlock,
    down1_w: VisionLin,
    down1_b: Arr,
    down2_w: VisionLin,
    down2_b: Arr,
    proj: VisionLin,
    proj_b: ?Arr,
    /// Precomputed 1D `inv_freq` `[head_dim / 4]` FP32 for `EncoderRope2D`.
    inv_freq: Arr,
    attn_rows: u32 = vision_attn_query_rows,

    pub fn init(gpa: std.mem.Allocator, v: step5_config.VisionConfig, w: *const model_weights.Weights) !Tower {
        return callCore("visionTowerInit", .{ gpa, v, w });
    }

    pub fn deinit(self: *Tower) void {
        callCore("visionTowerDeinit", .{self});
    }

    pub fn rowsOf(grid_h: u32, grid_w: u32) usize {
        const h1 = (grid_h + 1) / 2;
        const w1 = (grid_w + 1) / 2;
        const h2 = (h1 + 1) / 2;
        const w2 = (w1 + 1) / 2;
        return @as(usize, h2) * w2;
    }

    /// Transfers ownership of `out` and any captured `stages` handles into `o`.
    /// Registers the stage cleanup BEFORE `o.own(out)` and advances each handle's
    /// consumption cursor BEFORE passing it to `o.own` (which frees on `GraphTooLarge`).
    pub fn adoptEncodeOutput(o: *Ops, out: Arr, blk_len: usize, stages: ?*VisionStages) !Arr {
        if (stages) |st| {
            const blk_count = @min(blk_len, st.blocks.len);
            var ln_pre = st.ln_pre;
            var blk_next: usize = 0;
            var vision_out = st.vision_out;
            var down1_out = st.down1_out;
            var down2_out = st.down2_out;
            errdefer {
                if (ln_pre) |a| if (a.ctx != null) api.free(a);
                for (st.blocks[blk_next..blk_count]) |a| if (a.ctx != null) api.free(a);
                if (vision_out) |a| if (a.ctx != null) api.free(a);
                if (down1_out) |a| if (a.ctx != null) api.free(a);
                if (down2_out) |a| if (a.ctx != null) api.free(a);
                st.ln_pre = null;
                for (st.blocks) |*slot| slot.* = .{ .ctx = null };
                st.vision_out = null;
                st.down1_out = null;
                st.down2_out = null;
            }
            const owned = try o.own(out);
            if (ln_pre) |a| {
                ln_pre = null;
                _ = try o.own(a);
            }
            while (blk_next < blk_count) {
                const a = st.blocks[blk_next];
                blk_next += 1;
                _ = try o.own(a);
            }
            if (vision_out) |a| {
                vision_out = null;
                _ = try o.own(a);
            }
            if (down1_out) |a| {
                down1_out = null;
                _ = try o.own(a);
            }
            if (down2_out) |a| {
                down2_out = null;
                _ = try o.own(a);
            }
            return owned;
        }
        return o.own(out);
    }

    pub fn encodeImages(self: *const Tower, o: *Ops, pixel_values: Arr, stages: ?*VisionStages) !Arr {
        const out = try callCore("visionTowerEncodeImages", .{ self, o.s, pixel_values, stages });
        return adoptEncodeOutput(o, out, self.blocks.len, stages);
    }

    pub fn encodeHost(self: *const Tower, o: *Ops, pixels: []const u8, grid_h: u32, grid_w: u32) !Arr {
        return o.own(try callCore("visionTowerEncodeHost", .{ self, o.s, pixels, grid_h, grid_w }));
    }

    pub fn warmEngine(self: *const Tower) !void {
        return callCore("visionTowerWarmEngine", .{self});
    }

    /// Formats the warm pipeline marker key, distinguishing BF16 vs affine quantization `(bits, group)`.
    pub fn warmMarkerKey(v: step5_config.VisionConfig, affine_quant: ?step5_config.VisionQuant, buf: []u8) ![]const u8 {
        if (affine_quant) |q| {
            return std.fmt.bufPrint(buf, "step5/q{d}g{d}/{d}.{d}.{d}.{d}.{d}.{d}/w1", .{
                q.bits,
                q.group,
                v.width,
                v.heads,
                v.mlp_inter,
                v.patch_size,
                v.image_size,
                v.out_hidden,
            }) catch return error.Step5VisionKey;
        }
        return std.fmt.bufPrint(buf, "step5/bf16/{d}.{d}.{d}.{d}.{d}.{d}/w1", .{
            v.width,
            v.heads,
            v.mlp_inter,
            v.patch_size,
            v.image_size,
            v.out_hidden,
        }) catch return error.Step5VisionKey;
    }
};

// ── MTP Drafter & Per-Request State Layout (`step5_mtp`) ─────────────────────────────────────────

/// One drafted block: `ids = [t1, d_1, ..., d_n]` (`len == n + 1`) and per-draft softmax confidence `conf` (`len == n`).
pub const Draft = struct {
    gpa: std.mem.Allocator,
    ids: []u32,
    conf: []f32,
    n: usize,

    pub fn drafts(self: *const Draft) []const u32 {
        return if (self.ids.len > 1) self.ids[1..] else &.{};
    }

    pub fn deinit(self: *Draft) void {
        self.gpa.free(self.ids);
        self.gpa.free(self.conf);
        self.ids = &.{};
        self.conf = &.{};
        self.n = 0;
    }
};

/// Optional per-step FP32 hidden & logits captures for oracle parity verification (caller frees).
pub const StepCapture = struct {
    hidden: Arr = none,
    logits: Arr = none,

    pub fn deinit(self: *StepCapture) void {
        if (self.hidden.ctx != null) {
            api.free(self.hidden);
            self.hidden = none;
        }
        if (self.logits.ctx != null) {
            api.free(self.logits);
            self.logits = none;
        }
    }
};

pub const MtpMark = struct {
    committed_pos: usize = 0,
    layer_pos: [mtp_max_layers]usize = @splat(0),
    has_tail: [mtp_max_layers]bool = @splat(false),
    epoch: u64 = 0,
};

pub const MtpRequestState = struct {
    num_layers: usize = 0,
    window: usize = 0,
    hkv: usize = 0,
    head_dim: usize = 0,
    hidden_size: usize = 0,
    kv_cfg: kv_quant.KVQuantConfig = .dense,
    /// Total committed target tokens synced so far (`t_0 .. t_{committed_pos - 1}`).
    committed_pos: usize = 0,
    epoch: u64 = 1,
    layers: [mtp_max_layers]LayerState = undefined,
    /// Pending tail hidden `[1, hidden_size]` F32 per layer `k`: `h^{(k-1)}_{committed_pos - k - 1}`.
    tail_h: [mtp_max_layers]?Arr = @splat(null),
    has_tail: [mtp_max_layers]bool = @splat(false),
    /// Pre-allocated rollback mark buffers for all `num_layers` rings and pending tails.
    mark_kv: [mtp_max_layers][6]?Arr = @splat(@splat(null)),
    mark_tail_h: [mtp_max_layers]?Arr = @splat(null),
    marked: bool = false,

    pub fn init(cfg: step5_config.Config, num_layers: usize, kv_cfg: kv_quant.KVQuantConfig) MtpRequestState {
        const n = @min(num_layers, mtp_max_layers);
        var st: MtpRequestState = .{
            .num_layers = n,
            .window = cfg.sliding_window,
            .hkv = cfg.num_attention_groups,
            .head_dim = cfg.head_dim,
            .hidden_size = cfg.hidden_size,
            .kv_cfg = kv_cfg,
        };
        st.initLayers();
        return st;
    }

    fn initLayers(self: *MtpRequestState) void {
        for (0..self.num_layers) |k| {
            self.layers[k] = .{ .sliding = SlidingState.init(
                self.window,
                self.hkv,
                self.head_dim,
                self.kv_cfg,
            ) };
        }
    }

    pub fn deinit(self: *MtpRequestState) void {
        for (0..self.num_layers) |k| {
            self.layers[k].deinit();
            for (&self.mark_kv[k]) |*slot| freeOpt(slot);
            freeOpt(&self.tail_h[k]);
            freeOpt(&self.mark_tail_h[k]);
            self.has_tail[k] = false;
        }
        self.committed_pos = 0;
        self.marked = false;
        self.num_layers = 0;
    }

    /// Drops all allocated GPU buffers and resets logical state to position 0.
    pub fn reset(self: *MtpRequestState) void {
        self.epoch += 1;
        for (0..self.num_layers) |k| {
            self.layers[k].deinit();
            for (&self.mark_kv[k]) |*slot| freeOpt(slot);
            freeOpt(&self.tail_h[k]);
            freeOpt(&self.mark_tail_h[k]);
            self.has_tail[k] = false;
        }
        self.committed_pos = 0;
        self.marked = false;
        self.initLayers();
    }

    /// Resets logical positions to 0 while keeping pre-allocated ring and mark buffers resident.
    pub fn empty(self: *MtpRequestState) void {
        self.epoch += 1;
        for (0..self.num_layers) |k| {
            self.layers[k].empty();
            self.has_tail[k] = false;
        }
        self.committed_pos = 0;
        self.marked = false;
    }

    /// Pre-allocates all sliding rings, rollback ring backups, and `[1, H]` tail buffers (`mlx_pages.ringBuffer`).
    pub fn reserve(self: *MtpRequestState, s: api.Stream) !void {
        if (self.num_layers == 0) return;
        const owned = if (api.isStream(s)) api.engine.widePhase() else null;
        defer if (owned) |w| w.end();
        const h_shape = [_]c_int{ 1, ci(self.hidden_size) };
        for (0..self.num_layers) |k| {
            const sl = &self.layers[k].sliding;
            try sl.reserve(s);
            const srcs = slidingBlocks(sl);
            for (0..6) |i| if (srcs[i]) |b| if (self.mark_kv[k][i] == null) {
                self.mark_kv[k][i] = (try mlx_pages.ringBuffer(api.getShape(b), api.dtype(b), s)).array;
            };
            if (self.tail_h[k] == null) {
                self.tail_h[k] = (try mlx_pages.ringBuffer(&h_shape, .float32, s)).array;
            }
            if (self.mark_tail_h[k] == null) {
                self.mark_tail_h[k] = (try mlx_pages.ringBuffer(&h_shape, .float32, s)).array;
            }
        }
    }

    /// Dry-mode state setup for D97 `step5_plan` probes: reserves rings/tails and positions every layer at `pos -| (k + 1)`.
    pub fn dryState(self: *MtpRequestState, pos: usize, s: api.Stream) !void {
        if (!api.engine.dryOn()) return error.Step5DryStateNotDry;
        self.reset();
        errdefer self.reset();
        try self.reserve(s);
        self.committed_pos = pos;
        for (0..self.num_layers) |k| {
            self.layers[k].sliding.pos = pos -| (k + 1);
            self.has_tail[k] = pos > k;
        }
    }

    /// Exact pool-classed bytes currently held across all active rings, mark rings, and tail hidden slots.
    pub fn residentBytes(self: *const MtpRequestState) u64 {
        var total: u64 = 0;
        for (0..self.num_layers) |k| {
            total +|= self.layers[k].residentBytes();
            for (self.mark_kv[k]) |b| total +|= bufPoolBytes(b);
            total +|= bufPoolBytes(self.tail_h[k]);
            total +|= bufPoolBytes(self.mark_tail_h[k]);
        }
        return total;
    }

    pub fn mark(self: *MtpRequestState, s: api.Stream) !MtpMark {
        return callCore("mtpStateMark", .{ self, s });
    }

    pub fn dropMark(self: *MtpRequestState, mk: *const MtpMark) void {
        if (mk.epoch == self.epoch) self.marked = false;
    }

    pub fn rollback(self: *MtpRequestState, mk: *const MtpMark, s: api.Stream) !void {
        return callCore("mtpStateRollback", .{ self, mk, s });
    }

    pub fn truncate(self: *MtpRequestState, new_pos: usize) !void {
        if (new_pos > self.committed_pos) return error.Step5TruncatePastPos;
        if (new_pos == self.committed_pos) return;
        self.empty();
    }

    pub fn syncCommitted(self: *MtpRequestState, d: *const Drafter, m: *Model, ids: []const u32, h_target: Arr) !void {
        return callCore("mtpStateSyncCommitted", .{ self, d, m, ids, h_target });
    }
};

pub const MtpLayer = struct {
    enorm: Arr,
    hnorm: Arr,
    eh_proj: Lin,
    block: Layer,
    shared_head_norm: Arr,
    shared_head_out: Lin,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    num_layers: usize = 0,
    layers: [mtp_max_layers]MtpLayer = undefined,
    owned_arrays: std.ArrayList(Arr) = .empty,

    pub fn hasMtpWeights(cfg: *const step5_config.Config, w: *const model_weights.Weights) bool {
        if (cfg.num_nextn_predict_layers == 0) return false;
        var buf: [96]u8 = undefined;
        const k_bf = std.fmt.bufPrint(&buf, "model.layers.{d}.eh_proj.weight", .{cfg.num_hidden_layers}) catch return false;
        if (w.get(k_bf) != null) return true;
        const k_stq = std.fmt.bufPrint(&buf, "model.layers.{d}.eh_proj.trellis", .{cfg.num_hidden_layers}) catch return false;
        return w.get(k_stq) != null;
    }

    pub fn init(gpa: std.mem.Allocator, cfg: *const step5_config.Config, w: *model_weights.Weights, quant: Quant, s: api.Stream) !?Drafter {
        return callCore("mtpDrafterInit", .{ gpa, cfg, w, quant, s });
    }

    pub fn deinit(self: *Drafter) void {
        callCore("mtpDrafterDeinit", .{self});
    }

    pub fn ownedBytes(self: *const Drafter) u64 {
        var total: u64 = 0;
        for (self.owned_arrays.items) |a| total +|= ssm_cache.arrayBytes(a);
        return total;
    }

    pub fn newState(self: *const Drafter, cfg: step5_config.Config, kv_cfg: kv_quant.KVQuantConfig) MtpRequestState {
        return MtpRequestState.init(cfg, self.num_layers, kv_cfg);
    }

    pub fn warmKernels(self: *const Drafter, m: *Model, kv_cfg: kv_quant.KVQuantConfig) !void {
        return callCore("mtpDrafterWarmKernels", .{ self, m, kv_cfg });
    }

    pub fn draftBlock(self: *const Drafter, m: *Model, st: *MtpRequestState, t1: u32, h_target: ?Arr, max_drafts: usize) !Draft {
        return callCore("mtpDrafterDraftBlock", .{ self, m, st, t1, h_target, max_drafts });
    }

    pub fn draftBatch(
        self: *const Drafter,
        m: *Model,
        states: []const *MtpRequestState,
        t1s: []const u32,
        h_targets: []const Arr,
        max_drafts: usize,
        out: []Draft,
    ) !void {
        return callCore("mtpDrafterDraftBatch", .{ self, m, states, t1s, h_targets, max_drafts, out });
    }
};

// ── Speculative Verify & Plan Set Layout ─────────────────────────────────────────────────────────

/// An open speculative verify round's rollback mark and verified token block (`[t1, drafts...]`).
pub const Verify = struct {
    mark: ?Model.Mark = null,
    ids: [16]u32 = @splat(0),
    n: usize = 0,
};

pub const Phase = enum {
    forward,
    draft,
    sync_mtp,
    wide,
    joined,
};

/// One shape a dry probe executes: `rows` rows after a state `n` rows deep.
pub const Probe = struct {
    rows: usize,
    readout: Model.Readout,
    kv: kv_quant.KVQuantConfig,
    n: usize = 0,
    phase: Phase = .forward,
    keep_hidden: bool = false,
    image_rows: u32 = 0,
    joined: u8 = 0,
    drafter: ?*const Drafter = null,
    groups: []const u16 = &.{},
    ns: []const usize = &.{},
    lm_head_nax: bool = false,
    mtp_pos: usize = 0,
    mtp_pos_mixed: bool = false,
    mtp_cold_slots: u8 = 0,
    mtp_half_slots: u8 = 0,
};

pub const Key = Probe;
pub const Encode = struct { tower: *const Tower, max_patches: u64 };
pub const ArenaHost = plan_host.arena_host.ArenaHost;

pub const Plans = struct {
    gpa: std.mem.Allocator,
    alignment: u64 = plan_api.region.default_alignment,
    guard: u64 = plan_api.region.test_guard,
    reach: usize,
    joined: usize = 0,
    kv: kv_quant.KVQuantConfig,
    drafter: ?*const Drafter = null,
    sample: plan_host.sample_arena.State = .{},
    narrow: plan_api.region.Need = .{},
    encode: plan_api.region.Need = .{},
    region: plan_api.region.Need = .{},
    region_rows: usize = 0,
    wide_cache: plan_api.probe.WideCache = .empty,
    host: ArenaHost = .{},
    envelope_key: ?[32]u8 = null,
    envelope_dirty: bool = false,

    pub fn layoutWith(p: *const Plans, wide_need: plan_api.region.Need) plan_api.region.Layout {
        return p.host.layoutFor(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn billedArenaBytesWith(p: *const Plans, wide_need: plan_api.region.Need) u64 {
        return p.host.billedArenaBytes(p.narrow, wide_need.max(p.encode), p.alignment, p.guard);
    }

    pub fn deinit(p: *Plans) void {
        p.host.deinit();
        p.sample.deinit();
        p.wide_cache.deinit(p.gpa);
    }

    pub fn destroy(p: *Plans, gpa: std.mem.Allocator) void {
        p.deinit();
        gpa.destroy(p);
    }
};

// ── Reusable Stream Scratch, Request & Model (`step5_model`) ─────────────────────────────────────

pub const StreamScratch = struct {
    in_use: bool = false,
    picks: std.ArrayList(u32) = .empty,
    occurrences: std.ArrayList(u16) = .empty,
    slots: std.ArrayList(u32) = .empty,
    groups: std.ArrayList(u32) = .empty,
    mask_v: std.ArrayList(f32) = .empty,
    penalty: std.ArrayList(f32) = .empty,

    pub fn ensure(comptime T: type, list: *std.ArrayList(T), gpa: std.mem.Allocator, n: usize) ![]T {
        list.clearRetainingCapacity();
        try list.ensureTotalCapacity(gpa, n);
        list.items.len = n;
        return list.items;
    }

    pub fn deinit(self: *StreamScratch, gpa: std.mem.Allocator) void {
        self.picks.deinit(gpa);
        self.occurrences.deinit(gpa);
        self.slots.deinit(gpa);
        self.groups.deinit(gpa);
        self.mask_v.deinit(gpa);
        self.penalty.deinit(gpa);
    }
};

pub const ForwardOpts = struct {
    all_logits: bool = false,
    tap: ?*const Tap = null,
    debug: ?[]LayerDebug = null,
};

/// Per-request KV & DSA summary cache state across all layers, plus live restore points and logits blocks.
pub const Request = struct {
    gpa: ?std.mem.Allocator = null,
    model: ?*Model = null,
    config: step5_config.Config = .{},
    kv: kv_quant.KVQuantConfig = .dense,
    state: [max_layers]LayerState = undefined,
    num_layers: usize = 0,
    pos: usize = 0,
    reach: usize = 0,
    version: u64 = 0,
    epoch: u64 = 1,
    live_points: std.ArrayList(Model.Point) = .empty,
    point_fixed: [point_slots][max_layers][point_arrays]?Arr = @splat(@splat(@splat(null))),
    point_take: [point_slots]u64 = @splat(0),
    point_takes: u64 = 0,
    mark_fixed: [max_layers][point_arrays]?Arr = @splat(@splat(null)),
    marked: bool = false,
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    logits_fixed: [2]?Arr = .{ null, null },
    logits_turn: u1 = 0,
    seat: ?u8 = null,
    /// Open speculative verify round's pre-verify mark and verified token block (`step5_drafter`).
    verify: ?Verify = null,
    /// Per-request MTP-3 sliding-window KV & tail hidden state (`num_layers == 0` when MTP is off).
    mtp_state: MtpRequestState = .{},
    /// Un-normed FP32 target hidden handover (`[1, H]` F32, before `model.norm`), backed by `hidden_fixed`.
    last_hidden: ?Arr = null,
    hidden_fixed: ?Arr = null,
    /// Multi-row un-normed FP32 target hidden ring (`[verify_rows_max, H]` F32) for `takeVerifyHiddens`.
    verify_hiddens_fixed: ?Arr = null,
    verify_hiddens_len: usize = 0,

    /// Slot-request constructor matching `arch/arch_state.zig` (`RequestType(t).init(allocator, n)`).
    pub fn init(gpa: std.mem.Allocator, _: usize) !Request {
        return .{ .gpa = gpa };
    }

    /// Standalone constructor with explicit geometry and KV width (Wave 1 / oracle tests).
    pub fn initConfig(cfg: step5_config.Config, kv: kv_quant.KVQuantConfig) Request {
        var req_: Request = .{
            .config = cfg,
            .kv = kv,
            .num_layers = cfg.num_hidden_layers,
            .pos = 0,
        };
        req_.initStates();
        return req_;
    }

    /// Served constructor with allocator for live points.
    pub fn initServed(gpa: std.mem.Allocator, cfg: step5_config.Config, kv: kv_quant.KVQuantConfig) Request {
        var req_ = Request.initConfig(cfg, kv);
        req_.gpa = gpa;
        return req_;
    }

    /// Initializes `self` in place without returning a ~0.4 MiB `Request` temporary on the caller's stack.
    pub fn initServedInPlace(self: *Request, gpa: std.mem.Allocator, cfg: step5_config.Config, kv: kv_quant.KVQuantConfig) void {
        self.* = .{
            .gpa = gpa,
            .config = cfg,
            .kv = kv,
            .num_layers = cfg.num_hidden_layers,
            .pos = 0,
        };
        self.initStates();
    }

    pub fn ensureInit(self: *Request, cfg: step5_config.Config) void {
        if (self.num_layers == 0 and cfg.num_hidden_layers > 0) {
            self.config = cfg;
            self.num_layers = cfg.num_hidden_layers;
            self.initStates();
        }
    }

    pub fn initStates(self: *Request) void {
        const sc = self.config.sparse_config;
        for (0..self.num_layers) |l| {
            if (self.config.isSlidingLayer(l)) {
                self.state[l] = .{ .sliding = SlidingState.init(
                    self.config.sliding_window,
                    self.config.num_attention_groups,
                    self.config.head_dim,
                    self.kv,
                ) };
            } else {
                const is_sparse = self.config.isSparseLayer(l);
                self.state[l] = .{ .dsa = DsaState.init(
                    self.config.num_attention_groups,
                    self.config.head_dim,
                    if (is_sparse) sc.proxy_dim else 0,
                    if (is_sparse) sc.region_block_size else 8,
                    self.kv,
                ) };
            }
        }
    }

    pub fn freeLogits(self: *Request) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        self.logits_turn = 0;
    }

    pub fn freeHidden(self: *Request) void {
        fixed_ring.freeOne(&self.last_hidden);
        fixed_ring.freeOne(&self.hidden_fixed);
        fixed_ring.freeOne(&self.verify_hiddens_fixed);
        self.verify_hiddens_len = 0;
    }

    pub fn reset(self: *Request) void {
        self.version += 1;
        self.epoch += 1;
        self.dropLive();
        for (&self.point_fixed) |*slot| Model.freeArrays(slot[0..self.num_layers]);
        self.point_take = @splat(0);
        Model.freeArrays(self.mark_fixed[0..self.num_layers]);
        self.marked = false;
        self.freeLogits();
        self.freeHidden();
        self.verify = null;
        self.mtp_state.reset();
        for (0..self.num_layers) |l| self.state[l].deinit();
        self.pos = 0;
        self.reach = 0;
        self.rows_base = 0;
        self.initStates();
    }

    pub fn empty(self: *Request) void {
        self.version += 1;
        self.epoch += 1;
        self.dropLive();
        self.point_take = @splat(0);
        self.marked = false;
        fixed_ring.freeOne(&self.last_hidden);
        self.verify_hiddens_len = 0;
        self.verify = null;
        self.mtp_state.empty();
        for (0..self.num_layers) |l| self.state[l].empty();
        self.pos = 0;
    }

    pub fn detachOffload(self: *Request) void {
        for (self.state[0..self.num_layers]) |*layer| {
            if (layer.* == .dsa) layer.dsa.detachOffload();
        }
    }

    pub fn deinit(self: *Request) void {
        // A request that goes while it holds a seat leaves the conversation there; a seat's own parked request holds
        // none (a flush lends it, which leaves `model` set).
        if (self.seat) |i| if (self.model) |m| if (i < m.seats.len and m.seats[i].holder == self) m.parkSeat(self);
        self.dropLive();
        if (self.gpa) |a| self.live_points.deinit(a);
        for (&self.point_fixed) |*slot| Model.freeArrays(slot[0..self.num_layers]);
        Model.freeArrays(self.mark_fixed[0..self.num_layers]);
        self.freeLogits();
        self.freeHidden();
        self.verify = null;
        self.mtp_state.deinit();
        for (0..self.num_layers) |l| self.state[l].deinit();
        self.num_layers = 0;
        self.pos = 0;
        if (self.model) |m| {
            if (m.bound == self) m.bound = null;
            self.model = null;
        }
    }

    pub fn position(self: *const Request) usize {
        return self.pos;
    }

    pub fn residentBytes(self: *const Request) u64 {
        return callUpper("requestHeldBytes", .{self});
    }

    pub fn dropLive(self: *Request) void {
        for (self.live_points.items) |*p| self.releasePoint(p);
        self.live_points.clearRetainingCapacity();
    }

    pub fn releasePoint(self: *Request, p: *const Model.Point) void {
        if (p.slot < point_slots and self.point_take[p.slot] == p.take) self.point_take[p.slot] = 0;
    }

    pub fn holdsPoint(self: *const Request, p: *const Model.Point) bool {
        return p.slot < point_slots and p.take != 0 and self.point_take[p.slot] == p.take;
    }

    pub fn needsReserve(self: *const Request, need: usize) bool {
        for (self.state[0..self.num_layers]) |*st| {
            switch (st.*) {
                .sliding => |*sl| {
                    if (!sl.kv_cfg.isQuant()) {
                        if (sl.k_bf16 == null or sl.v_bf16 == null) return true;
                    } else if (sl.kv_cfg.scheme == .sym_i8) {
                        if (sl.k_q == null or sl.k_s == null or
                            sl.v_q == null or sl.v_s == null) return true;
                    } else {
                        if (sl.k_q == null or sl.k_s == null or sl.k_b == null or
                            sl.v_q == null or sl.v_s == null or sl.v_b == null) return true;
                    }
                },
                .dsa => |*d| {
                    if (need > 0) {
                        if (d.kv_bf16) |kv| if (kv.cap < need) return true;
                        if (d.k_qstore) |ks| if (ks.cap < need) return true;
                        if (d.v_qstore) |vs| if (vs.cap < need) return true;
                    }
                    if (d.proxy_dim > 0 and d.region_size > 0) {
                        if (need / d.region_size > d.summary.cap) return true;
                        if (d.region_size > 1 and (d.pending_k_buf == null or d.pending_z_buf == null)) return true;
                    }
                },
            }
        }
        if (self.model) |m| {
            if (m.keep_hidden or m.mtp_layers > 0) {
                if (self.hidden_fixed == null or self.verify_hiddens_fixed == null) return true;
                if (m.mtp_layers > 0 and (self.mtp_state.num_layers != m.mtp_layers or !std.meta.eql(self.mtp_state.kv_cfg, self.kv) or self.mtp_state.tail_h[0] == null)) return true;
            }
        }
        return false;
    }

    pub fn truncate(self: *Request, new_pos: usize) !void {
        return callCore("requestTruncate", .{ self, new_pos });
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    config: step5_config.Config,
    s: api.Stream,
    embed: Arr = none,
    embed_gpu: ?exl3.stq_embed.Gather = null,
    embed_gather: ?EmbedGather = null,
    final_norm: Arr = none,
    lm_head: Lin = .{},
    layers: [max_layers]Layer = undefined,
    stq_experts: [max_layers]?exl3.Ragged = @splat(null),
    vision: ?Tower = null,
    owned_arrays: std.ArrayList(Arr) = .empty,
    experts: ?*expert_stream.Engine = null,
    streamed: bool = false,
    quant: Quant = .{},
    serves_requests: bool = false,
    plans: ?*Plans = null,
    recorded: ?*Plans = null,
    placeholder: ?Arr = null,
    tap: ?*const Tap = null,
    pinned: ?Pinned = null,
    own: Request = .{},
    // restoreEnd runs while lent, the scheduler sidecar hook runs after unbinding.
    restored_offload_slot: ?u8 = null,
    bound: ?*Request = null,
    own_lent: bool = false,
    seats: []Seat = &.{},
    seat_clock: u64 = 0,
    logits_fixed: [2]?Arr = .{ null, null },
    logits_turn: u1 = 0,
    logits_rows: c_int = verify_rows_max,
    ids_fixed: ?Arr = null,
    rows_lm_head_nax: ?bool = null,
    last_moe_acc: ?Arr = null,
    stream_scratch: StreamScratch = .{},
    prefetch_lead_rows: u8 = 0,
    prefetch_n: u8 = 12,
    prefetch_m: u8 = 1,
    router_bias_host: [max_layers]?[]f32 = @splat(null),
    /// When true, capture un-normed FP32 residual before `model.norm` into `Request.{hidden_fixed,verify_hiddens_fixed}`.
    keep_hidden: bool = false,
    /// Number of loaded MTP layers (`0..=3`) for pre-allocating `Request.mtp_state` in `reserveFor`.
    mtp_layers: usize = 0,
    /// Prompt-tail hidden capture state for MTP priming across multi-row prefill (`arch.forward` / `step5_drafter`).
    prime_tail_want: usize = 0,
    prime_tail_buf: ?[]f32 = null,
    prime_tail_rows: usize = 0,

    pub const Sources = struct {
        experts: ?*expert_stream.Engine = null,
        dir: ?[]const u8 = null,
        quant: Quant = .{},
        served: bool = false,
    };

    pub const Pinned = struct {
        layer: u16,
        prepared: expert_stream.Prepared,
    };

    pub const Readout = enum { all, last, none, hidden_last };

    pub const VisionRows = struct {
        rows: Arr,
        offset: usize = 0,
    };

    pub const Seg = struct {
        request: *Request,
        id: u32,
    };

    pub const Group = struct {
        request: *Request,
        ids: []const u32,
    };

    pub const Point = struct {
        pos: usize,
        slot: u8,
        take: u64,
        held: [max_layers]u16 = @splat(0),
        pending: [max_layers]u8 = @splat(0),
        disk_id: ?u64 = null,
    };

    pub const Mark = struct {
        pos: usize,
        epoch: u64,
        held: [max_layers]u16 = @splat(0),
        pending: [max_layers]u8 = @splat(0),
    };

    pub const Seat = arch_seats.Seat(Request);
    pub const Lent = arch_seats.Lent(Request);
    pub const RowsLmHeadNax = arch_seats.ScopedOptBool;
    pub const ids_rows: c_int = @import("../billing/policy.zig").PREFILL_CHUNK_LADDER[0];

    // ── Seats & Request Binding ──────────────────────────────────────────────────────────────────

    pub fn setSeats(self: *Model, n: usize) !void {
        for (self.seats) |*seat| if (seat.holder != null or seat.req.pos > 0) return error.Step5SeatsInUse;
        const seats = try self.gpa.alloc(Seat, @min(n, arch_seats.max));
        for (self.seats) |*seat| seat.req.deinit();
        self.gpa.free(self.seats);
        for (seats, 0..) |*seat, i| {
            seat.* = .{};
            seat.req.initServedInPlace(self.gpa, self.config, self.own.kv);
            seat.req.seat = @intCast(i);
        }
        self.seats = seats;
    }

    pub fn takeSeat(self: *Model, r: *Request, i: usize) void {
        r.ensureInit(self.config);
        arch_seats.swapTake(Request, Model, Arr, self.seats, &self.seat_clock, self.bound, self, r, i);
    }

    pub fn parkSeat(self: *Model, r: *Request) void {
        const seat_idx = r.seat orelse return;
        std.debug.assert(self.seats[seat_idx].holder == r);
        if (r.marked or r.pos == 0) {
            r.marked = false;
            r.reset();
        }
        arch_seats.swapPark(Request, Arr, self.seats, &self.seat_clock, &self.bound, r);
    }

    pub fn isParkedSeat(self: *const Model, r: *const Request) bool {
        return arch_seats.isParked(Request, self.seats, r);
    }

    pub fn dropSeat(self: *Model, i: usize) void {
        arch_seats.drop(Request, self.seats, i);
    }

    pub fn keepsRecord(self: *const Model) bool {
        return arch_seats.keepsRecord(Request, self.serves_requests, self.bound);
    }

    pub fn bind(self: *Model, r: *Request) void {
        r.ensureInit(self.config);
        r.model = self;
        self.bound = r;
        self.own_lent = false;
    }

    pub fn unbind(self: *Model, was: ?*Request) void {
        self.bound = was;
        self.own_lent = false;
    }

    pub fn lend(self: *Model, r: *Request) Lent {
        r.ensureInit(self.config);
        r.model = self;
        return Lent.lend(&self.bound, &self.own_lent, &self.serves_requests, r);
    }

    pub fn lendOwn(self: *Model) Lent {
        return Lent.lendOwn(&self.bound, &self.own_lent, &self.serves_requests);
    }

    pub fn lendFor(self: *Model, r: ?*Request) ?Lent {
        return self.lend(r orelse return null);
    }

    pub fn enterForward(self: *Model, r: ?*Request) Lent {
        return if (r) |req_| self.lend(req_) else self.lendOwn();
    }

    pub fn checkLent(self: *const Model) !void {
        if (!arch_seats.isLent(self.serves_requests, self.bound != null, self.own_lent)) return error.Step5NoBoundRequest;
    }

    pub fn req(self: *Model) *Request {
        return self.bound orelse &self.own;
    }

    pub fn reqConst(self: *const Model) *const Request {
        return self.bound orelse &self.own;
    }

    pub fn liveReq(self: *Model) !*Request {
        try self.checkLent();
        return self.req();
    }

    pub fn liveReqConst(self: *const Model) !*const Request {
        try self.checkLent();
        return self.reqConst();
    }

    pub fn pin(self: *Model, layer: u16) !void {
        self.unpin();
        const engine = self.experts orelse return;
        if (!self.config.isMoeLayer(layer)) return;
        const e_num = self.config.moe_num_experts;
        const ids = try self.gpa.alloc(u16, e_num);
        defer self.gpa.free(ids);
        for (ids, 0..) |*d, i| d.* = @intCast(i);
        self.pinned = .{ .layer = layer, .prepared = try engine.prepareHost(layer, ids) };
    }

    pub fn unpin(self: *Model) void {
        if (self.pinned) |*p| {
            p.prepared.deinit();
            self.pinned = null;
        }
    }

    pub fn probeWide(_: *Model) !void {}

    // ── Leaf State Helpers ───────────────────────────────────────────────────────────────────────

    pub fn reset(self: *Model) void {
        self.dropLastMoeAcc();
        self.req().reset();
    }

    pub fn empty(self: *Model) void {
        self.dropLastMoeAcc();
        self.req().empty();
    }

    pub fn dropLastMoeAcc(self: *Model) void {
        if (self.last_moe_acc) |a| {
            api.free(a);
            self.last_moe_acc = null;
        }
    }

    pub fn newRequest(self: *const Model, kv: kv_quant.KVQuantConfig) Request {
        return Request.initConfig(self.config, kv);
    }

    pub fn pushRowsLmHeadNax(self: *Model, v: ?bool) RowsLmHeadNax {
        return arch_seats.ScopedOptBool.push(&self.rows_lm_head_nax, v);
    }

    pub fn makeLogitsBlocks(self: *Model) !void {
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ self.logits_rows, ci(self.config.vocab_size) }, .float32, self.s);
        self.logits_turn = 0;
    }

    pub fn freeLogitsBlocks(self: *Model) void {
        fixed_ring.freeSlice(&self.logits_fixed);
    }

    pub fn requestLogitsRows(self: *const Model) c_int {
        return if (self.keep_hidden or self.mtp_layers > 0) verify_rows_max else 1;
    }

    pub fn makeRequestLogits(self: *Model, r: *Request) !void {
        if (self.keep_hidden or self.mtp_layers > 0) try self.makeHiddenBlocks(r);
        const want_rows = self.requestLogitsRows();
        if (r.logits_fixed[0]) |b0| if (r.logits_fixed[1] != null and api.getShape(b0)[0] >= want_rows) return;
        const owned = api.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&r.logits_fixed, &.{ want_rows, ci(self.config.vocab_size) }, .float32, self.s);
    }

    pub fn makeHiddenBlocks(self: *Model, r: *Request) !void {
        if (r.hidden_fixed != null and r.verify_hiddens_fixed != null) return;
        const owned = api.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShape(&r.hidden_fixed, &.{ 1, ci(self.config.hidden_size) }, .float32, self.s);
        try fixed_ring.ensureShape(&r.verify_hiddens_fixed, &.{ verify_rows_max, ci(self.config.hidden_size) }, .float32, self.s);
    }

    pub fn ensureMtpState(self: *Model, r: *Request, num_layers: usize) !*MtpRequestState {
        const want = @min(num_layers, mtp_max_layers);
        if (r.mtp_state.num_layers != want or !std.meta.eql(r.mtp_state.kv_cfg, r.kv)) {
            r.mtp_state.deinit();
            r.mtp_state = MtpRequestState.init(self.config, want, r.kv);
        }
        if (want > 0 and r.mtp_state.tail_h[0] == null) {
            try r.mtp_state.reserve(self.s);
        }
        return &r.mtp_state;
    }

    pub fn dropHidden(self: *Model) void {
        const r = self.req();
        fixed_ring.freeOne(&r.last_hidden);
        r.verify_hiddens_len = 0;
    }

    pub fn clearPrimeTail(self: *Model) void {
        if (self.prime_tail_buf) |b| {
            self.gpa.free(b);
            self.prime_tail_buf = null;
        }
        self.prime_tail_want = 0;
        self.prime_tail_rows = 0;
    }

    pub fn hasHandover(self: *const Model, r: *const Request) bool {
        return self.keep_hidden and r.last_hidden != null;
    }

    pub fn takeVerifyHiddens(self: *const Model, r: *Request, keep: usize) ?Arr {
        const len = r.verify_hiddens_len;
        r.verify_hiddens_len = 0;
        const buf = r.verify_hiddens_fixed orelse return null;
        if (keep == 0 or keep > len) return null;
        return api.slice(buf, &.{ 0, 0 }, &.{ ci(keep), ci(self.config.hidden_size) }, &.{ 1, 1 }) catch null;
    }

    pub fn makeIdsBlock(self: *Model) !void {
        try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, self.s);
    }

    pub fn idsInput(self: *Model, ids: []const i32) !Arr {
        if (ids.len > ids_rows) return error.Step5IdsPastBlock;
        const block = self.ids_fixed orelse return error.Step5IdsBlockMissing;
        return fixed_ring.idsInputU32(block, ids, self.s);
    }

    pub fn splicesImage(self: *const Model, ids: []const u32, image: ?VisionRows) bool {
        const vr = image orelse return false;
        const n_img = api.size(vr.rows) / self.config.hidden_size;
        return vr.offset < n_img and std.mem.indexOfScalar(u32, ids, self.config.image_token_id) != null;
    }

    pub fn storesExceed(self: *const Model, reach: usize) bool {
        const req_ = self.reqConst();
        for (req_.state[0..self.config.num_hidden_layers]) |*st| {
            if (st.storesExceed(reach, self.s)) return true;
        }
        return false;
    }

    pub fn keepLivePoint(self: *Model) !void {
        const req_ = try self.liveReq();
        if (req_.live_points.items.len == live_point_cap) {
            const old = req_.live_points.orderedRemove(0);
            req_.releasePoint(&old);
        }
        try req_.live_points.ensureUnusedCapacity(req_.gpa orelse self.gpa, 1);
        req_.live_points.appendAssumeCapacity(try self.point());
    }

    pub fn dropLive(self: *Model) void {
        self.req().dropLive();
    }

    pub fn releasePoint(self: *Model, p: *const Point) void {
        self.req().releasePoint(p);
    }

    pub fn holdsPoint(self: *const Model, p: *const Point) bool {
        return self.reqConst().holdsPoint(p);
    }

    pub fn freeArrays(arrays: [][point_arrays]?Arr) void {
        for (arrays) |*row| for (row) |*a| if (a.*) |x| {
            api.free(x);
            a.* = null;
        };
    }

    pub fn dropMark(self: *Model, mk: *Mark) void {
        const req_ = self.req();
        if (mk.epoch == req_.epoch) req_.marked = false;
    }

    pub fn keepRowsApplies(_: *const Model, _: *const Mark, _: usize) bool {
        return false;
    }

    pub fn keepRows(_: *Model, _: *const Mark, _: usize) !void {
        return error.SpecDecodeUnsupported;
    }

    pub fn canDryWarm(self: *const Model) bool {
        return plan_api.dryWarmEligibleNow(api.isStream(self.s), self.plans != null or self.recorded != null, tp_mod.on());
    }

    /// Whether streamed STQ wide prefill retains `last_moe_acc` across the layer boundary (`l -> l+1`).
    pub fn prefillSplitKeepAccLive(use_split: bool, rows: c_int, on_engine: bool, has_drop: bool, warm_cache_only: bool) bool {
        return use_split and rows >= 512 and on_engine and !has_drop and !warm_cache_only;
    }

    pub fn prefillSplitAsync(use_split: bool, rows: c_int, on_engine: bool, dry: bool, has_drop: bool, warm_cache_only: bool) bool {
        return !dry and prefillSplitKeepAccLive(use_split, rows, on_engine, has_drop, warm_cache_only);
    }

    // ── Cross-Unit Forward Entrypoints (implemented in `step5_forward.o`) ────────────────────────

    pub fn init(gpa: std.mem.Allocator, cfg: step5_config.Config, w: *model_weights.Weights, s: api.Stream) !*Model {
        return callCore("modelInitWith", .{ gpa, cfg, w, s, Sources{} });
    }

    pub fn initWith(gpa: std.mem.Allocator, cfg: step5_config.Config, w: *model_weights.Weights, s: api.Stream, src: Sources) !*Model {
        return callCore("modelInitWith", .{ gpa, cfg, w, s, src });
    }

    pub fn deinit(self: *Model) void {
        callCore("modelDeinit", .{self});
    }

    pub fn initPrefetchBias(self: *Model) !void {
        return callCore("modelInitPrefetchBias", .{self});
    }

    pub fn reserveFor(self: *Model, reach: usize) !void {
        return callCore("modelReserveFor", .{ self, reach });
    }

    pub fn dryState(self: *Model, n: usize, reach: usize) !void {
        return callCore("modelDryState", .{ self, n, reach });
    }

    pub fn dryHandover(self: *Model) !void {
        return callCore("modelDryHandover", .{self});
    }

    pub fn embedRows(self: *Model, ids: []const u32) !Arr {
        return callCore("modelEmbedRowsWith", .{ self, ids, null });
    }

    pub fn embedRowsWith(self: *Model, ids: []const u32, image: ?VisionRows) !Arr {
        return callCore("modelEmbedRowsWith", .{ self, ids, image });
    }

    pub fn passLayer(self: *Model, l: usize, hs: Arr, pos: usize) !Arr {
        return callCore("modelPassLayer", .{ self, l, hs, pos });
    }

    pub fn releaseLayer(self: *Model, l: usize) void {
        callCore("modelReleaseLayer", .{ self, l });
    }

    pub fn readout(self: *Model, hs: Arr, mode: Readout) !Arr {
        return callCore("modelReadout", .{ self, hs, mode });
    }

    pub fn forwardReadout(self: *Model, ids: []const u32, mode: Readout) !Arr {
        return callCore("modelForwardServed", .{ self, ids, null, mode });
    }

    pub fn forwardServed(self: *Model, ids: []const u32, image: ?VisionRows, mode: Readout) !Arr {
        return callCore("modelForwardServed", .{ self, ids, image, mode });
    }

    pub fn forwardSplicedServed(self: *Model, ids: []const u32, image: ?VisionRows, mode: Readout) !Arr {
        return callCore("modelForwardSplicedServed", .{ self, ids, image, mode });
    }

    pub fn extendRows(self: *Model, segs: []const Seg) !Arr {
        return callCore("modelExtendRows", .{ self, segs });
    }

    pub fn extendGroups(self: *Model, groups: []const Group) !Arr {
        return callCore("modelExtendGroups", .{ self, groups });
    }

    pub fn point(self: *Model) !Point {
        return callCore("modelPoint", .{self});
    }

    pub fn pointArrays(self: *const Model, p: *const Point, out: [][point_arrays]?Arr) !void {
        return callCore("modelPointArrays", .{ self, p, out });
    }

    pub fn rollbackPoint(self: *Model, p: *const Point, for_rows: usize) !void {
        return callCore("modelRollbackPoint", .{ self, p, for_rows });
    }

    pub fn capturePoint(self: *const Model, out: [][point_arrays]?Arr) !void {
        return callCore("modelCapturePoint", .{ self, out });
    }

    pub fn captureFixed(self: *const Model, out: [][point_arrays]?Arr) !void {
        return callCore("modelCaptureFixed", .{ self, out });
    }

    pub fn captureRows(self: *const Model, out: [][point_arrays]?Arr, pos: usize) !void {
        return callCore("modelCaptureRows", .{ self, out, pos });
    }

    pub fn restorePoint(self: *Model, from: []const [point_arrays]?Arr, pos: usize, ids: []const u32) !void {
        return callCore("modelRestorePoint", .{ self, from, pos, ids });
    }

    pub fn restoreBegin(self: *Model, kv: kv_quant.KVQuantConfig, pos: usize) !void {
        return callCore("modelRestoreBegin", .{ self, kv, pos });
    }

    pub fn restoreDest(self: *Model, l: usize, field: usize, row: usize, dtype: api.Dtype, shape: []const c_int) ![]u8 {
        return callCore("modelRestoreDest", .{ self, l, field, row, dtype, shape });
    }

    pub fn restoreEnd(self: *Model, pos: usize, ids: []const u32, rows: []const [point_arrays]usize) !void {
        return callCore("modelRestoreEnd", .{ self, pos, ids, rows });
    }

    pub fn mark(self: *Model) !Mark {
        return callCore("modelMark", .{self});
    }

    pub fn markSpan(self: *Model, span: usize) !Mark {
        _ = span;
        return self.mark();
    }

    pub fn rollbackTo(self: *Model, mk: *const Mark, replay: []const u32) !void {
        return callCore("modelRollbackTo", .{ self, mk, replay });
    }

    pub fn warmAll(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const Drafter) !void {
        return callCore("modelWarmAll", .{ self, rows, kv, drafter });
    }

    pub fn warmMtpDry(self: *Model, d: *const Drafter, kv: kv_quant.KVQuantConfig) !void {
        return callCore("modelWarmMtpDry", .{ self, d, kv });
    }

    pub fn warmJoinedGroups(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const Drafter) !void {
        return callCore("modelWarmJoinedGroups", .{ self, rows, kv, drafter });
    }

    pub fn warmJoined(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
        return callCore("modelWarmJoined", .{ self, rows, kv });
    }

    pub fn warmKernels(self: *Model) !void {
        return callCore("modelWarmKernels", .{self});
    }
};

/// Writes rows `[start, stop)` of `joined` (`[total_rows, vocab]`) into `req`'s next sole logits ring block
/// and returns a `[1, stop - start, vocab]` view.
pub fn writeGroupBlock(req: *Request, joined: Arr, start: c_int, stop: c_int, rows: c_int, s: api.Stream) !Arr {
    return fixed_ring.writeGroupBlock(&req.logits_fixed, &req.logits_turn, joined, start, stop, rows, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Step5LogitsBlocksHeld,
        else => e,
    };
}

// ── Cross-Unit Hook Contracts ────────────────────────────────────────────────────────────────────

/// Forward-unit C-ABI signatures invoked by `step5_types` methods (`sushi_step5_forward_*`).
pub const CoreHookSigs = struct {
    pub const dsaDetachOffload = fn (self: *DsaState) void;
    pub const dsaEmptyOffload = fn (self: *DsaState) void;
    pub const requestTruncate = fn (self: *Request, new_pos: usize) anyerror!void;

    pub const modelInitWith = fn (gpa: std.mem.Allocator, cfg: step5_config.Config, w: *model_weights.Weights, s: api.Stream, src: Model.Sources) anyerror!*Model;
    pub const modelDeinit = fn (self: *Model) void;
    pub const modelInitPrefetchBias = fn (self: *Model) anyerror!void;
    pub const modelReserveFor = fn (self: *Model, reach: usize) anyerror!void;
    pub const modelDryState = fn (self: *Model, n: usize, reach: usize) anyerror!void;
    pub const modelDryHandover = fn (self: *Model) anyerror!void;
    pub const modelEmbedRowsWith = fn (self: *Model, ids: []const u32, image: ?Model.VisionRows) anyerror!Arr;
    pub const modelPassLayer = fn (self: *Model, l: usize, hs: Arr, pos: usize) anyerror!Arr;
    pub const modelReleaseLayer = fn (self: *Model, l: usize) void;
    pub const modelReadout = fn (self: *Model, hs: Arr, mode: Model.Readout) anyerror!Arr;
    pub const modelForwardServed = fn (self: *Model, ids: []const u32, image: ?Model.VisionRows, mode: Model.Readout) anyerror!Arr;
    pub const modelForwardSplicedServed = fn (self: *Model, ids: []const u32, image: ?Model.VisionRows, mode: Model.Readout) anyerror!Arr;
    pub const modelExtendRows = fn (self: *Model, segs: []const Model.Seg) anyerror!Arr;
    pub const modelExtendGroups = fn (self: *Model, groups: []const Model.Group) anyerror!Arr;
    pub const modelPoint = fn (self: *Model) anyerror!Model.Point;
    pub const modelPointArrays = fn (self: *const Model, p: *const Model.Point, out: [][point_arrays]?Arr) anyerror!void;
    pub const modelRollbackPoint = fn (self: *Model, p: *const Model.Point, for_rows: usize) anyerror!void;
    pub const modelCapturePoint = fn (self: *const Model, out: [][point_arrays]?Arr) anyerror!void;
    pub const modelCaptureFixed = fn (self: *const Model, out: [][point_arrays]?Arr) anyerror!void;
    pub const modelCaptureRows = fn (self: *const Model, out: [][point_arrays]?Arr, pos: usize) anyerror!void;
    pub const modelRestorePoint = fn (self: *Model, from: []const [point_arrays]?Arr, pos: usize, ids: []const u32) anyerror!void;
    pub const modelRestoreBegin = fn (self: *Model, kv: kv_quant.KVQuantConfig, pos: usize) anyerror!void;
    pub const modelRestoreDest = fn (self: *Model, l: usize, field: usize, row: usize, dtype: api.Dtype, shape: []const c_int) anyerror![]u8;
    pub const modelRestoreEnd = fn (self: *Model, pos: usize, ids: []const u32, rows: []const [point_arrays]usize) anyerror!void;
    pub const modelMark = fn (self: *Model) anyerror!Model.Mark;
    pub const modelRollbackTo = fn (self: *Model, mk: *const Model.Mark, replay: []const u32) anyerror!void;
    pub const modelWarmAll = fn (self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const Drafter) anyerror!void;
    pub const modelWarmMtpDry = fn (self: *Model, d: *const Drafter, kv: kv_quant.KVQuantConfig) anyerror!void;
    pub const modelWarmJoinedGroups = fn (self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const Drafter) anyerror!void;
    pub const modelWarmJoined = fn (self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) anyerror!void;
    pub const modelWarmKernels = fn (self: *Model) anyerror!void;

    pub const mtpStateMark = fn (self: *MtpRequestState, s: api.Stream) anyerror!MtpMark;
    pub const mtpStateRollback = fn (self: *MtpRequestState, mk: *const MtpMark, s: api.Stream) anyerror!void;
    pub const mtpStateSyncCommitted = fn (self: *MtpRequestState, d: *const Drafter, m: *Model, ids: []const u32, h_target: Arr) anyerror!void;

    pub const mtpDrafterInit = fn (gpa: std.mem.Allocator, cfg: *const step5_config.Config, w: *model_weights.Weights, quant: Quant, s: api.Stream) anyerror!?Drafter;
    pub const mtpDrafterDeinit = fn (self: *Drafter) void;
    pub const mtpDrafterWarmKernels = fn (self: *const Drafter, m: *Model, kv_cfg: kv_quant.KVQuantConfig) anyerror!void;
    pub const mtpDrafterDraftBlock = fn (self: *const Drafter, m: *Model, st: *MtpRequestState, t1: u32, h_target: ?Arr, max_drafts: usize) anyerror!Draft;
    pub const mtpDrafterDraftBatch = fn (self: *const Drafter, m: *Model, states: []const *MtpRequestState, t1s: []const u32, h_targets: []const Arr, max_drafts: usize, out: []Draft) anyerror!void;

    pub const visionTowerInit = fn (gpa: std.mem.Allocator, v: step5_config.VisionConfig, w: *const model_weights.Weights) anyerror!Tower;
    pub const visionTowerDeinit = fn (self: *Tower) void;
    pub const visionTowerEncodeImages = fn (self: *const Tower, s: api.Stream, pixel_values: Arr, stages: ?*VisionStages) anyerror!Arr;
    pub const visionTowerEncodeHost = fn (self: *const Tower, s: api.Stream, pixels: []const u8, grid_h: u32, grid_w: u32) anyerror!Arr;
    pub const visionTowerWarmEngine = fn (self: *const Tower) anyerror!void;
};

/// Upper-unit C-ABI callbacks exported by `step5/arch.zig` (`sushi_step5_upper_*`) and called from `step5_forward.o`.
pub const UpperHookSigs = struct {
    pub const requestHeldBytes = fn (r: *const Request) u64;
    pub const planRun = fn (m: *Model, ids: []const u32, vision: ?Model.VisionRows, readout: Model.Readout) anyerror!Arr;
    pub const windowBytes = fn (m: *Model, gpa: std.mem.Allocator, rows: u64, chunk: u64) anyerror!u64;
    pub const groupDraftWidth = fn (drafts: usize, joined: usize, slots: usize) usize;
    pub const unpinKvp = fn (ctx: ?*anyopaque, entry_id: u64) void;
};

pub inline fn callCore(comptime name: []const u8, args: anytype) @typeInfo(@field(CoreHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_step5_forward_" ++ name, @field(CoreHookSigs, name), args);
}

pub inline fn callUpper(comptime name: []const u8, args: anytype) @typeInfo(@field(UpperHookSigs, name)).@"fn".return_type.? {
    return unit_call.callTyped("sushi_step5_upper_" ++ name, @field(UpperHookSigs, name), args);
}
