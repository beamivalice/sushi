//! Muse-Glimmer-1.5 Cooler `Model` owner (weights, default request, forward entrypoints).
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");
const weights_mod = @import("glimmer_weights.zig");
const attn = @import("glimmer_attn.zig");
const fwd = @import("glimmer_forward.zig");
const dflash2 = @import("glimmer_dflash2.zig");

pub const Arr = api.Arr;
pub const Config = cfg.Config;
pub const ModelConfig = model_mod.ModelConfig;
pub const Trunk = trunk.Trunk;
pub const ForwardCtx = trunk.ForwardCtx;
pub const Request = state.Request;
pub const Group = state.Group;
pub const ForwardOpts = types.ForwardOpts;
pub const VisionInput = types.VisionInput;
pub const TapSpec = types.TapSpec;

/// Sets `PassPhase` only when no outer caller has already tagged the pass (`.other`),
/// so callers like `decode_tick`, `prefill_job`, `glimmer_sched`, and `glimmer_drafter`
/// keep their exact phase metadata while untagged paths (`c=1` decode, `generate`, `bench`)
/// are classified accurately instead of landing under `phase=other`.
const PhaseGuard = struct {
    restore: bool = false,
    prev: api.engine.PassPhase = .{},

    fn begin(want: api.engine.PassPhase) PhaseGuard {
        const prev = api.engine.setPassPhase(want);
        if (prev.kind != .other) {
            _ = api.engine.setPassPhase(prev);
            return .{};
        }
        return .{ .restore = true, .prev = prev };
    }

    fn end(self: PhaseGuard) void {
        if (self.restore) _ = api.engine.setPassPhase(self.prev);
    }
};

fn groupPassPhase(groups: []const Group) api.engine.PassPhase {
    var total_rows: usize = 0;
    var all_single = true;
    for (groups) |g| {
        if (g.rows != 1) all_single = false;
        total_rows +|= g.rows;
    }
    const slots: u16 = @intCast(@min(groups.len, std.math.maxInt(u16)));
    const rows: u16 = @intCast(@min(total_rows, std.math.maxInt(u16)));
    return .{
        .kind = if (all_single) .decode else .prefill,
        .active_slots = slots,
        .total_rows = rows,
    };
}

pub const DFlash2Box = struct {
    allocator: std.mem.Allocator,
    state: dflash2.DFlash2State,

    pub fn deinitAndDestroy(self: *DFlash2Box) void {
        const a = self.allocator;
        self.state.deinit(a);
        a.destroy(self);
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    config: Config,
    kv_mode: types.GlobalKvMode,
    weights: weights_mod.GlimmerWeights,
    storage: trunk.Weights,
    own: Request,
    s: api.Stream,
    drafter: ?*dflash2.DFlash2Weights = null,

    pub fn init(allocator: std.mem.Allocator, mc: *const ModelConfig, raw_weights: *trunk.Weights, s: api.Stream) !*Model {
        const c = Config.of(mc) orelse return error.GlimmerConfigMissing;
        try c.validate();
        const kv_mode = types.GlobalKvMode.ofModelConfig(mc) orelse return error.GlimmerKvWidthUnsupported;

        const scope = api.enter(s);
        defer scope.end();

        // Keep vision weights in `raw_weights` so `loadVisionEncoder` finds them after `initTrunk`.
        var vision_keys: std.ArrayList([]const u8) = .empty;
        defer vision_keys.deinit(allocator);
        {
            var it = raw_weights.map.keyIterator();
            while (it.next()) |k| {
                if (types.isVisionKey(k.*)) try vision_keys.append(allocator, k.*);
            }
        }
        var remaining = trunk.Weights.init(raw_weights.allocator);
        errdefer remaining.deinit();
        try remaining.map.ensureTotalCapacity(@intCast(vision_keys.items.len));

        var gw = try weights_mod.GlimmerWeights.init(allocator, &c, raw_weights);
        errdefer gw.deinit();

        const self = try allocator.create(Model);
        errdefer allocator.destroy(self);

        // Infallible handoff: text weights stay in `self.storage`; vision entries return to `raw_weights`.
        var storage = raw_weights.*;
        for (vision_keys.items) |k| {
            if (storage.map.fetchRemove(k)) |kv| {
                remaining.map.putAssumeCapacityNoClobber(kv.key, kv.value);
            }
        }
        self.* = .{
            .allocator = allocator,
            .config = c,
            .kv_mode = kv_mode,
            .weights = gw,
            .storage = storage,
            .own = Request.initFor(&c, kv_mode),
            .s = s,
            .drafter = null,
        };
        raw_weights.* = remaining;
        return self;
    }

    pub fn deinit(self: *Model) void {
        const scope = api.enter(self.s);
        defer scope.end();
        self.own.deinit();
        if (self.drafter) |df| {
            df.deinit(self.allocator);
            self.allocator.destroy(df);
            self.drafter = null;
        }
        self.weights.deinit();
        self.storage.deinit();
        self.allocator.destroy(self);
    }

    pub fn validateDrafterConfig(target: *const Config, draft: *const dflash2.DFlash2Config) !void {
        try draft.validateTargetLayers(target.num_hidden_layers);
        if (draft.hidden_size != target.hidden_size) return error.InvalidDFlash2Config;
        if (draft.block_size < 2 or draft.block_size > types.dflash2_max_block) return error.InvalidDFlash2Config;
        if (draft.mask_token_id >= target.vocab_size) return error.InvalidDFlash2Config;
        if (draft.hasSelector() and target.vocab_size > draft.vocab_size) return error.DFlash2SelectorVocabMismatch;
        if (draft.target_layer_ids.len > types.max_tap_layers) return error.InvalidDFlash2TapCount;
    }

    pub fn loadDrafter(self: *Model, io: std.Io, draft_dir: []const u8) !void {
        const scope = api.enter(self.s);
        defer scope.end();
        var pre_cfg = try dflash2.DFlash2Config.parseFromDir(io, self.allocator, draft_dir);
        defer pre_cfg.deinit(self.allocator);
        try validateDrafterConfig(&self.config, &pre_cfg);

        var loaded = try dflash2.DFlash2Weights.loadFromDir(io, self.allocator, self.s, draft_dir);
        errdefer loaded.deinit(self.allocator);
        try validateDrafterConfig(&self.config, &loaded.config);

        const ptr = try self.allocator.create(dflash2.DFlash2Weights);
        ptr.* = loaded;
        if (self.drafter) |old| {
            if (self.own.dflash) |op| {
                const box: *DFlash2Box = @ptrCast(@alignCast(op));
                box.deinitAndDestroy();
                self.own.dflash = null;
            }
            old.deinit(self.allocator);
            self.allocator.destroy(old);
        }
        self.drafter = ptr;
        self.config.dflash2 = .{
            .enabled = true,
            .num_layers = ptr.config.num_hidden_layers,
            .num_kv_heads = ptr.config.num_key_value_heads,
            .head_dim = ptr.config.head_dim,
            .sliding_window = ptr.config.sliding_window,
            .block_size = ptr.config.block_size,
            .elem_bytes = @intCast(api.itemsize(ptr.hidden_norm)),
            .weight_bytes = ptr.byteSize(),
        };
    }

    pub fn hasDrafter(self: *const Model) bool {
        return self.drafter != null;
    }

    pub fn drafterBlockSize(self: *const Model) u32 {
        return if (self.drafter) |df| df.config.block_size else 0;
    }

    pub fn drafterWindow(self: *const Model) usize {
        return if (self.drafter) |df| (if (df.config.sliding_window > 0) df.config.sliding_window else 4096) else 2048;
    }

    pub fn drafterTapLayers(self: *const Model, out: []usize) usize {
        const df = self.drafter orelse return 0;
        const n = @min(df.config.target_layer_ids.len, out.len);
        for (df.config.target_layer_ids[0..n], 0..) |lid, i| out[i] = lid;
        return n;
    }

    fn ensureDFlashState(self: *Model, r: *Request, start_pos: u32) !*dflash2.DFlash2State {
        const df = self.drafter orelse return error.GlimmerDrafterMissing;
        if (r.dflash) |op| {
            const box: *DFlash2Box = @ptrCast(@alignCast(op));
            return &box.state;
        }
        const box = try self.allocator.create(DFlash2Box);
        errdefer self.allocator.destroy(box);
        box.* = .{
            .allocator = self.allocator,
            .state = try dflash2.DFlash2State.init(self.allocator, &df.config, start_pos, df.act_dtype),
        };
        r.dflash = @ptrCast(box);
        return &box.state;
    }

    fn ingestTapsFor(self: *Model, r: *Request, start_pos: usize, taps: []const Arr) !void {
        const df = self.drafter orelse return;
        const pos_u32: u32 = std.math.cast(u32, start_pos) orelse return error.GlimmerContextExceeded;
        const st = try self.ensureDFlashState(r, pos_u32);
        if (st.abs_pos != pos_u32) {
            st.reset(pos_u32);
        }
        try dflash2.ingestTargetTaps(df, st, self.s, taps);
    }

    fn ingestGroupTaps(self: *Model, groups: []const Group, start_positions: []const usize, taps: []const Arr) !void {
        const df = self.drafter orelse return;
        if (taps.len == 0) return;
        if (groups.len == 1) {
            try self.ingestTapsFor(groups[0].req, start_positions[0], taps);
            return;
        }
        var sub_taps: [types.max_batch][types.max_tap_layers]Arr = undefined;
        var items: [types.max_batch]dflash2.IngestBatchItem = undefined;
        var built: usize = 0;
        defer for (0..built) |bi| {
            for (sub_taps[bi][0..taps.len]) |a| api.free(a);
        };
        var row_off: usize = 0;
        for (groups, 0..) |g, gi| {
            const row_end = row_off + g.rows;
            const pos_u32: u32 = std.math.cast(u32, start_positions[gi]) orelse return error.GlimmerContextExceeded;
            const st = try self.ensureDFlashState(g.req, pos_u32);
            if (st.abs_pos != pos_u32) st.reset(pos_u32);
            @memset(sub_taps[gi][0..taps.len], api.none);
            built = gi + 1;
            for (taps, 0..) |full_t, ti| {
                sub_taps[gi][ti] = try types.rows(full_t, row_off, row_end);
            }
            items[gi] = .{ .state = st, .captures = sub_taps[gi][0..taps.len] };
            row_off = row_end;
        }
        try dflash2.ingestTargetTapsBatch(df, self.s, items[0..groups.len]);
    }

    pub fn draftBlock(self: *Model, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) !types.Draft {
        return self.draftBlockInternal(r, t1, limit, temp, seed, false);
    }

    pub fn draftBlockTree(self: *Model, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64) !types.Draft {
        return self.draftBlockInternal(r, t1, limit, temp, seed, temp <= 0.0);
    }

    fn draftBlockInternal(self: *Model, r: *Request, t1: u32, limit: ?u32, temp: f32, seed: ?u64, build_tree: bool) !types.Draft {
        const df = self.drafter orelse return error.GlimmerDrafterMissing;
        if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
        const scope = api.enter(self.s);
        defer scope.end();
        const phase_guard = PhaseGuard.begin(.{ .kind = .mtp_draft, .active_slots = 1, .total_rows = 1 });
        defer phase_guard.end();
        const pos_u32: u32 = std.math.cast(u32, r.cache.pos) orelse return error.GlimmerContextExceeded;
        const st = try self.ensureDFlashState(r, pos_u32);
        if (st.abs_pos != pos_u32) st.reset(pos_u32);
        const max_drafts: u32 = df.config.block_size -| 1;
        const n_drafts: u32 = @max(@as(u32, 1), @min(max_drafts, limit orelse max_drafts));
        var prng = std.Random.DefaultPrng.init(seed orelse 0x9e37_79b9_7f4a_7c15);
        var res = try dflash2.draftBlock(
            self.allocator,
            df,
            st,
            self.s,
            self.weights.embed_tokens,
            self.weights.lm_head,
            t1,
            .{
                .block_size = n_drafts + 1,
                .use_selector = true,
                .temperature = temp,
                .random = if (temp > 0.0) prng.random() else null,
                .return_logits = false,
                .build_tree = build_tree,
                .tree_temp = dflash2.default_tree_temp,
            },
        );
        defer res.deinit(self.allocator);

        const ids_out = try self.allocator.alloc(u32, 1 + res.tokens.len);
        errdefer self.allocator.free(ids_out);
        const conf_out = try self.allocator.alloc(f32, res.conf.len);
        errdefer self.allocator.free(conf_out);
        ids_out[0] = t1;
        @memcpy(ids_out[1..], res.tokens);
        // `drafter_round.Rounds` + `drafter_rows.Policy` consume log-odds (`sigmoid(conf) = p`).
        for (res.conf, conf_out) |p, *dst| {
            const pc = std.math.clamp(if (std.math.isFinite(p)) p else 0.5, 1.0e-4, 1.0 - 1.0e-4);
            dst.* = @log(pc / (1.0 - pc));
        }
        return .{
            .allocator = self.allocator,
            .ids = ids_out,
            .conf = conf_out,
            .tree = res.tree,
        };
    }

    pub fn draftBlocksBatch(
        self: *Model,
        reqs: []const *Request,
        t1s: []const u32,
        limits: []const u32,
        temp: f32,
        seed: ?u64,
        out_drafts: []types.Draft,
    ) !void {
        const n = reqs.len;
        if (n == 0 or n > types.max_batch or t1s.len != n or limits.len != n or out_drafts.len != n) {
            return error.InvalidGlimmerInput;
        }
        if (n == 1) {
            out_drafts[0] = try self.draftBlock(reqs[0], t1s[0], limits[0], temp, seed);
            return;
        }
        const df = self.drafter orelse return error.GlimmerDrafterMissing;
        const scope = api.enter(self.s);
        defer scope.end();

        const max_drafts: u32 = df.config.block_size -| 1;
        var states: [types.max_batch]*dflash2.DFlash2State = undefined;
        var n_drafts_buf: [types.max_batch]u32 = undefined;
        var total_rows: usize = 0;
        for (reqs, limits, 0..) |r, lim, i| {
            if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
            const pos_u32: u32 = std.math.cast(u32, r.cache.pos) orelse return error.GlimmerContextExceeded;
            const st = try self.ensureDFlashState(r, pos_u32);
            if (st.abs_pos != pos_u32) st.reset(pos_u32);
            states[i] = st;
            const nd: u32 = @max(@as(u32, 1), @min(max_drafts, lim));
            n_drafts_buf[i] = nd;
            total_rows += nd + 1;
        }

        const phase_guard = PhaseGuard.begin(.{
            .kind = .mtp_draft,
            .active_slots = @intCast(n),
            .total_rows = @intCast(@min(total_rows, std.math.maxInt(u16))),
        });
        defer phase_guard.end();

        var ids_bufs: [types.max_batch][]u32 = undefined;
        var conf_bufs: [types.max_batch][]f32 = undefined;
        var items: [types.max_batch]dflash2.DraftBatchItem = undefined;
        var alloc_done: usize = 0;
        errdefer for (0..alloc_done) |i| {
            self.allocator.free(ids_bufs[i]);
            self.allocator.free(conf_bufs[i]);
        };

        for (0..n) |i| {
            const nd: usize = n_drafts_buf[i];
            const ids_out = try self.allocator.alloc(u32, 1 + nd);
            errdefer self.allocator.free(ids_out);
            const conf_out = try self.allocator.alloc(f32, nd);
            ids_out[0] = t1s[i];
            ids_bufs[i] = ids_out;
            conf_bufs[i] = conf_out;
            items[i] = .{
                .state = states[i],
                .anchor_token = t1s[i],
                .block_len = n_drafts_buf[i] + 1,
                .draft_out = ids_out[1..],
                .conf_out = conf_out,
            };
            alloc_done = i + 1;
        }

        var prng = std.Random.DefaultPrng.init(seed orelse 0x9e37_79b9_7f4a_7c15);
        try dflash2.draftBlocksBatch(
            self.allocator,
            df,
            self.s,
            self.weights.embed_tokens,
            self.weights.lm_head,
            items[0..n],
            .{
                .use_selector = true,
                .temperature = temp,
                .random = if (temp > 0.0) prng.random() else null,
                .head_act_mode = .w4a16,
            },
        );

        for (0..n) |i| {
            for (conf_bufs[i]) |*dst| {
                const p = dst.*;
                const pc = std.math.clamp(if (std.math.isFinite(p)) p else 0.5, 1.0e-4, 1.0 - 1.0e-4);
                dst.* = @log(pc / (1.0 - pc));
            }
            out_drafts[i] = .{
                .allocator = self.allocator,
                .ids = ids_bufs[i],
                .conf = conf_bufs[i],
            };
        }
    }

    pub fn verifyPlain(self: *Model, r: *Request, id: u32) !Arr {
        // Opens a 1-row verification frame identically to `verifyBlock` so `drafter_round.zig`'s
        // unconditional `finish(0)` and `errdefer abort()` keep target KV & DFlash-2 KV atomic.
        return self.verifyBlock(r, &.{id});
    }

    pub fn verifyBlock(self: *Model, r: *Request, ids: []const u32) !Arr {
        return self.verifyInternal(r, ids, null);
    }

    pub fn verifyTree(self: *Model, r: *Request, ids: []const u32, tree: types.TreeMeta) !Arr {
        try tree.validate();
        if (ids.len != tree.len) return error.InvalidGlimmerTree;
        return self.verifyInternal(r, ids, tree);
    }

    fn verifyInternal(self: *Model, r: *Request, ids: []const u32, tree: ?types.TreeMeta) !Arr {
        const scope = api.enter(self.s);
        defer scope.end();
        if (ids.len == 0 or ids.len > types.dflash2_max_block) return error.InvalidGlimmerInput;
        if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
        const start_pos = r.cache.pos;
        const df = self.drafter;
        const v_rows: u16 = @intCast(@min(ids.len, std.math.maxInt(u16)));
        const phase_guard = PhaseGuard.begin(if (ids.len == 1)
            .{ .kind = .decode, .active_slots = 1, .total_rows = 1 }
        else
            .{ .kind = .mtp_verify, .active_slots = 1, .total_rows = v_rows, .verify_rows = v_rows });
        defer phase_guard.end();

        var tap_ids_buf: [types.max_tap_layers]usize = undefined;
        const tap_len: usize = if (df) |d| d.config.target_layer_ids.len else 0;
        const tap_opt: ?TapSpec = if (df) |d| blk: {
            for (d.config.target_layer_ids, 0..) |lid, i| tap_ids_buf[i] = lid;
            break :blk .{ .layers = tap_ids_buf[0..tap_len], .outputs = r.verify_taps[0..tap_len] };
        } else null;

        r.verify_tap_count = tap_len;
        r.verify_start_pos = start_pos;
        errdefer {
            r.cache.pos = start_pos;
            r.clearVerify();
        }

        const logits_2d = try self.forward(r, ids, .{
            .mode = .logits,
            .all_logits = true,
            .taps = tap_opt,
            .tree = tree,
        });
        defer api.free(logits_2d);
        const lsh = api.getShape(logits_2d);
        return api.reshape(logits_2d, &.{ 1, lsh[0], lsh[1] });
    }

    pub fn finishVerify(self: *Model, r: *Request, accepted: usize) !void {
        const scope = api.enter(self.s);
        defer scope.end();
        const start_pos = r.verify_start_pos orelse return error.GlimmerVerifyNotOpen;

        const verified = r.cache.pos -| start_pos;
        const keep = std.math.add(usize, 1, accepted) catch return error.InvalidGlimmerInput;
        if (keep > verified) return error.InvalidGlimmerInput;

        // Ingest kept taps BEFORE committing `r.cache.pos` / clearing verify metadata so any error
        // leaves `r.verify_start_pos` intact for caller's `abortVerify` rollback.
        if (self.drafter != null and r.verify_tap_count > 0) {
            var kept_taps: [types.max_tap_layers]Arr = @splat(api.none);
            defer for (kept_taps[0..r.verify_tap_count]) |a| api.free(a);
            for (0..r.verify_tap_count) |i| {
                const full_t = r.verify_taps[i];
                if (full_t.ctx == null) return error.GlimmerVerifyNotOpen;
                kept_taps[i] = if (keep == verified) try api.retain(full_t) else try types.rows(full_t, 0, keep);
            }
            try self.ingestTapsFor(r, start_pos, kept_taps[0..r.verify_tap_count]);
        }

        // O(1) target rollback: 13 Global NoPE caches are linear and 39 SWA-2048 rings carry 512 slack rows (>> 16).
        r.cache.pos = start_pos + keep;
        r.clearVerify();
    }

    /// Finishes a speculative tree verify frame along strictly increasing `path` (`path[0] == 0`),
    /// compacting non-contiguous SWA/Global KV slots into `[start_pos, start_pos + path.len)` and
    /// gathering exact accepted taps for DFlash-2 ingestion. Skips compaction when `path` is contiguous.
    pub fn finishVerifyTree(self: *Model, r: *Request, path: []const u32) !void {
        const scope = api.enter(self.s);
        defer scope.end();
        const start_pos = r.verify_start_pos orelse return error.GlimmerVerifyNotOpen;
        const verified = r.cache.pos -| start_pos;
        const keep = path.len;
        if (keep == 0 or keep > verified or keep > types.dflash2_max_block or path[0] != 0) return error.InvalidGlimmerInput;

        var need_compact = false;
        for (1..keep) |i| {
            if (path[i] <= path[i - 1] or path[i] >= verified) return error.InvalidGlimmerInput;
            if (path[i] != @as(u32, @intCast(i))) need_compact = true;
        }
        if (!need_compact) {
            return self.finishVerify(r, keep - 1);
        }

        // Validate tap handles BEFORE compacting KV slots so malformed state fails atomically.
        if (self.drafter != null and r.verify_tap_count > 0) {
            for (0..r.verify_tap_count) |i| {
                if (r.verify_taps[i].ctx == null) return error.GlimmerVerifyNotOpen;
            }
        }

        // Compact target KV slots `start_pos + path[i] -> start_pos + i` (only touches slots >= start_pos,
        // so `0..start_pos-1` stays untouched if a subsequent step fails and caller calls `abortVerify`).
        for (r.cache.swaSlice()) |swa_c| {
            try attn.compactKv(swa_c, start_pos, r.spec.ring_cap, path);
        }
        for (r.cache.globalSlice()) |glob_c| {
            try attn.compactKv(glob_c, start_pos, 0, path);
        }

        if (self.drafter != null and r.verify_tap_count > 0) {
            const idx_arr = try api.newData(path.ptr, &.{@intCast(keep)}, .uint32);
            defer api.free(idx_arr);
            var kept_taps: [types.max_tap_layers]Arr = @splat(api.none);
            defer for (kept_taps[0..r.verify_tap_count]) |a| api.free(a);
            var o: @import("../tensor_ops.zig").Ops = .{ .s = self.s };
            defer o.deinit();
            for (0..r.verify_tap_count) |i| {
                const full_t = r.verify_taps[i];
                if (full_t.ctx == null) return error.GlimmerVerifyNotOpen;
                kept_taps[i] = try o.result(try o.take(full_t, idx_arr, 0));
            }
            try self.ingestTapsFor(r, start_pos, kept_taps[0..r.verify_tap_count]);
        }

        r.cache.pos = start_pos + keep;
        r.clearVerify();
    }

    pub fn finishVerifyBatch(self: *Model, reqs: []const *Request, accepteds: []const usize) !void {
        const n = reqs.len;
        if (n == 0) return;
        if (n > types.max_batch or accepteds.len != n) return error.InvalidGlimmerInput;
        if (n == 1) return self.finishVerify(reqs[0], accepteds[0]);

        const scope = api.enter(self.s);
        defer scope.end();

        var start_positions: [types.max_batch]usize = undefined;
        var keeps: [types.max_batch]usize = undefined;
        var tap_counts: [types.max_batch]usize = undefined;
        const want_taps: usize = if (self.drafter) |df| df.config.target_layer_ids.len else 0;

        for (reqs, accepteds, 0..) |r, acc, i| {
            for (reqs[i + 1 ..]) |other| {
                if (other == r) return error.InvalidGlimmerInput;
            }
            const start_pos = r.verify_start_pos orelse return error.GlimmerVerifyNotOpen;
            const verified = r.cache.pos -| start_pos;
            const keep = std.math.add(usize, 1, acc) catch return error.InvalidGlimmerInput;
            if (keep > verified) return error.InvalidGlimmerInput;
            start_positions[i] = start_pos;
            keeps[i] = keep;
            tap_counts[i] = r.verify_tap_count;
            if (want_taps > 0 and r.verify_tap_count > 0) {
                if (r.verify_tap_count != want_taps) return error.InvalidDFlash2TapCount;
                _ = std.math.cast(u32, start_pos) orelse return error.GlimmerContextExceeded;
                for (0..want_taps) |ti| {
                    if (r.verify_taps[ti].ctx == null) return error.GlimmerVerifyNotOpen;
                }
            }
        }

        if (self.drafter) |df| {
            var kept_taps: [types.max_batch][types.max_tap_layers]Arr = undefined;
            var items: [types.max_batch]dflash2.IngestBatchItem = undefined;
            var n_items: usize = 0;
            defer for (0..n_items) |ii| {
                for (kept_taps[ii][0..want_taps]) |a| api.free(a);
            };
            for (reqs, 0..) |r, i| {
                if (tap_counts[i] == 0) continue;
                const pos_u32: u32 = std.math.cast(u32, start_positions[i]) orelse return error.GlimmerContextExceeded;
                const st = try self.ensureDFlashState(r, pos_u32);
                if (st.abs_pos != pos_u32) st.reset(pos_u32);
                const verified = r.cache.pos -| start_positions[i];
                @memset(kept_taps[n_items][0..want_taps], api.none);
                const slot_idx = n_items;
                n_items += 1;
                for (0..want_taps) |ti| {
                    const full_t = r.verify_taps[ti];
                    kept_taps[slot_idx][ti] = if (keeps[i] == verified) try api.retain(full_t) else try types.rows(full_t, 0, keeps[i]);
                }
                items[slot_idx] = .{ .state = st, .captures = kept_taps[slot_idx][0..want_taps] };
            }
            if (n_items > 0) {
                try dflash2.ingestTargetTapsBatch(df, self.s, items[0..n_items]);
            }
        }

        for (reqs, 0..) |r, i| {
            r.cache.pos = start_positions[i] + keeps[i];
            r.clearVerify();
        }
    }

    pub fn abortVerify(self: *Model, r: *Request) void {
        const scope = api.enter(self.s);
        defer scope.end();
        if (r.verify_start_pos) |start_pos| {
            r.cache.pos = start_pos;
        }
        r.clearVerify();
    }

    pub fn request(self: *Model, ctx: *const ForwardCtx) *Request {
        return state.requestOf(ctx) orelse &self.own;
    }

    pub fn embedRaw(self: *Model, ids: []const u32) !Arr {
        return fwd.embedRaw(self.s, &self.weights, ids);
    }

    pub fn embedNormed(self: *Model, ids: []const u32, vision: ?VisionInput) !Arr {
        return fwd.embedNormed(self.s, &self.config, &self.weights, ids, vision);
    }

    pub fn lmHead(self: *Model, hidden: Arr, skip_softcap: bool) !Arr {
        return fwd.lmHead(self.s, &self.config, &self.weights, hidden, skip_softcap);
    }

    pub fn forward(self: *Model, req: *Request, ids: []const u32, opts: ForwardOpts) !Arr {
        const scope = api.enter(self.s);
        defer scope.end();

        const t_len: usize = if (opts.vision) |vis| blk: {
            if (vis.full_embeds.ctx != null) {
                const sh = api.getShape(vis.full_embeds);
                if (sh.len == 2 and sh[0] > 0) break :blk @intCast(sh[0]);
                if (sh.len == 3 and sh[0] == 1 and sh[1] > 0) break :blk @intCast(sh[1]);
                return error.InvalidGlimmerInput;
            }
            break :blk ids.len;
        } else ids.len;

        if (t_len == 0) return error.InvalidGlimmerInput;
        const next_pos = std.math.add(usize, req.cache.pos, t_len) catch return error.GlimmerContextExceeded;
        try req.reserve(next_pos);

        const phase_guard = PhaseGuard.begin(if (t_len == 1)
            .{ .kind = .decode, .active_slots = 1, .total_rows = 1 }
        else
            .{ .kind = .prefill, .active_slots = 1, .total_rows = @intCast(@min(t_len, std.math.maxInt(u16))) });
        defer phase_guard.end();

        const emb = try self.embedNormed(ids, opts.vision);
        defer api.free(emb);

        const groups = [_]Group{.{ .req = req, .rows = t_len }};
        const h = try fwd.forwardGroupsRawTree(self.allocator, self.s, &self.config, &self.weights, &groups, emb, opts.taps, opts.tree);
        defer api.free(h);

        // Compute output BEFORE advancing `req.cache.pos` so an `lmHead` failure never desyncs
        // `req.cache.pos` from caller's `ctx.cache.step`.
        const out: Arr = switch (opts.mode) {
            .skip_head => api.none,
            .hidden => try api.retain(h),
            .logits, .raw_logits => blk: {
                const skip_sc = opts.skip_softcap or opts.mode == .raw_logits;
                if (opts.all_logits or t_len == 1) {
                    break :blk try self.lmHead(h, skip_sc);
                }
                const last = try types.rows(h, t_len - 1, t_len);
                defer api.free(last);
                break :blk try self.lmHead(last, skip_sc);
            },
        };
        errdefer api.free(out);
        try req.cache.advance(t_len);
        return out;
    }

    pub fn forwardGroupsRaw(self: *Model, groups: []const Group, emb: Arr, taps: ?TapSpec) !Arr {
        const phase_guard = if (groups.len > 0) PhaseGuard.begin(groupPassPhase(groups)) else PhaseGuard{};
        defer phase_guard.end();
        return fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, groups, emb, taps);
    }

    /// Runs `forwardGroupsRaw` and, when a DFlash-2 drafter is attached, captures & ingests each
    /// group's target taps at its current `req.cache.pos` (used by packed prefill).
    pub fn forwardGroupsAutoTaps(self: *Model, groups: []const Group, emb: Arr) !Arr {
        if (groups.len == 0 or groups.len > types.max_batch) return error.InvalidGlimmerInput;
        const scope = api.enter(self.s);
        defer scope.end();
        const phase_guard = PhaseGuard.begin(groupPassPhase(groups));
        defer phase_guard.end();
        const df = self.drafter orelse return fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, groups, emb, null);

        var start_pos: [types.max_batch]usize = undefined;
        for (groups, 0..) |g, i| start_pos[i] = g.req.cache.pos;

        var tap_ids_buf: [types.max_tap_layers]usize = undefined;
        var tap_outs_buf: [types.max_tap_layers]Arr = @splat(api.none);
        const n_taps = df.config.target_layer_ids.len;
        defer for (tap_outs_buf[0..n_taps]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        for (df.config.target_layer_ids, 0..) |lid, i| tap_ids_buf[i] = lid;
        const tap_opt: TapSpec = .{ .layers = tap_ids_buf[0..n_taps], .outputs = tap_outs_buf[0..n_taps] };

        const h = try fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, groups, emb, tap_opt);
        errdefer api.free(h);
        try self.ingestGroupTaps(groups, start_pos[0..groups.len], tap_outs_buf[0..n_taps]);
        return h;
    }

    pub fn joinPlain(self: *Model, reqs: []const *Request, ids: []const u32) !Arr {
        if (reqs.len == 0 or reqs.len != ids.len or reqs.len > types.max_batch) return error.InvalidGlimmerInput;
        const scope = api.enter(self.s);
        defer scope.end();
        const slots_u16: u16 = @intCast(reqs.len);
        const phase_guard = PhaseGuard.begin(.{ .kind = .decode, .active_slots = slots_u16, .total_rows = slots_u16 });
        defer phase_guard.end();

        var groups: [types.max_batch]Group = undefined;
        var start_pos: [types.max_batch]usize = undefined;
        for (reqs, 0..) |r, i| {
            if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
            for (reqs[i + 1 ..]) |other| {
                if (other == r) return error.InvalidGlimmerInput;
            }
            const next_pos = std.math.add(usize, r.cache.pos, 1) catch return error.GlimmerContextExceeded;
            try r.reserve(next_pos);
            groups[i] = .{ .req = r, .rows = 1 };
            start_pos[i] = r.cache.pos;
        }
        const emb = try self.embedNormed(ids, null);
        defer api.free(emb);

        var tap_ids_buf: [types.max_tap_layers]usize = undefined;
        var tap_outs_buf: [types.max_tap_layers]Arr = @splat(api.none);
        const n_taps: usize = if (self.drafter) |df| df.config.target_layer_ids.len else 0;
        defer for (tap_outs_buf[0..n_taps]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        const tap_opt: ?TapSpec = if (self.drafter) |df| blk: {
            for (df.config.target_layer_ids, 0..) |lid, i| tap_ids_buf[i] = lid;
            break :blk .{ .layers = tap_ids_buf[0..n_taps], .outputs = tap_outs_buf[0..n_taps] };
        } else null;

        const h = try fwd.forwardGroupsRaw(self.allocator, self.s, &self.config, &self.weights, groups[0..reqs.len], emb, tap_opt);
        defer api.free(h);

        // Compute logits BEFORE advancing any request's `cache.pos` or drafter state so an `lmHead`
        // failure leaves every joined request synchronized with its `ctx.cache.step`.
        const logits = try self.lmHead(h, false);
        errdefer api.free(logits);

        if (n_taps > 0) {
            try self.ingestGroupTaps(groups[0..reqs.len], start_pos[0..reqs.len], tap_outs_buf[0..n_taps]);
        }
        for (reqs) |r| try r.cache.advance(1);
        return logits;
    }
};

/// `RuntimeTraits.forward` entrypoint called by Sushi's scheduler, generator, and KLD harness.
pub fn forwardTrunk(xfm: *Trunk, ctx: *ForwardCtx, ids_arr: Arr) !Arr {
    const op = state.ofConst(xfm).model orelse return error.GlimmerModelMissing;
    const m: *Model = @ptrCast(@alignCast(op));
    const scope = api.enter(m.s);
    defer scope.end();

    const r = m.request(ctx);
    if (ctx.cache.step == 0 and r.cache.pos != 0) r.reset();
    if (r.verify_start_pos != null) return error.GlimmerVerifyOpen;
    if (ctx.cache.step != r.cache.pos) return error.GlimmerCachePositionMismatch;

    const sh = api.getShape(ids_arr);
    if (sh.len != 2 or sh[0] != 1 or sh[1] <= 0) return error.InvalidGlimmerInput;
    const t_len: usize = @intCast(sh[1]);
    if (api.dtype(ids_arr) != .int32 and api.dtype(ids_arr) != .uint32) return error.InvalidGlimmerInput;

    const host_ids = try api.hostResult(u32, ids_arr, m.config.vocab_size);
    if (host_ids.len != t_len) return error.InvalidGlimmerInput;

    const want_reserve = @max(r.cache.pos + t_len, @min(r.limit, ctx.cache.end_tokens));
    try r.reserve(want_reserve);

    // Media splicing: `ctx.vision_embeddings` holds `[1, total_media_rows, hidden]` (or `[total, hidden]`)
    // for all `<|patch|>` (`image_token_id`) and `<|video|>` (`video_token_id`) slots in the prompt.
    var vis_positions: []usize = &.{};
    defer if (vis_positions.len > 0) m.allocator.free(vis_positions);
    var vis_slice: Arr = api.none;
    defer api.free(vis_slice);
    var vis_consumed: usize = 0;
    const vis: ?VisionInput = if (ctx.vision_embeddings) |ve| blk: {
        var count: usize = 0;
        for (host_ids) |id| {
            if (id == m.config.image_token_id or id == m.config.video_token_id) count += 1;
        }
        if (count == 0) break :blk null;
        const vsh = api.getShape(ve);
        const flat_ve = if (vsh.len == 3 and vsh[0] == 1)
            try api.reshape(ve, &.{ vsh[1], vsh[2] })
        else if (vsh.len == 2)
            try api.retain(ve)
        else
            return error.ImageSpliceMismatch;
        defer api.free(flat_ve);
        const fsh = api.getShape(flat_ve);
        const end_off = try std.math.add(usize, ctx.vision_splice_offset, count);
        if (fsh[0] < 0 or fsh[1] <= 0 or end_off > @as(usize, @intCast(fsh[0])) or std.math.cast(u32, fsh[1]) != m.config.hidden_size) {
            return error.ImageSpliceMismatch;
        }
        vis_slice = try types.rows(flat_ve, ctx.vision_splice_offset, end_off);
        vis_positions = try m.allocator.alloc(usize, count);
        var pi: usize = 0;
        for (host_ids, 0..) |id, ti| {
            if (id == m.config.image_token_id or id == m.config.video_token_id) {
                vis_positions[pi] = ti;
                pi += 1;
            }
        }
        vis_consumed = count;
        break :blk .{ .patch_rows = vis_slice, .positions = vis_positions };
    } else null;

    const mode: types.Mode = if (ctx.skip_lm_head) .skip_head else .logits;
    const start_pos = r.cache.pos;

    var tap_ids_buf: [types.max_tap_layers]usize = undefined;
    var tap_outs_buf: [types.max_tap_layers]Arr = @splat(api.none);
    var tap_spec_val: TapSpec = .{};
    const auto_dflash_taps = (ctx.capture_layers == null and m.drafter != null);
    const tap_opt: ?TapSpec = if (ctx.capture_layers) |cl| blk: {
        if (cl.ids.len > types.max_tap_layers or cl.out.len < cl.ids.len) return error.InvalidGlimmerInput;
        for (cl.ids, 0..) |id, i| tap_ids_buf[i] = id;
        tap_spec_val = .{ .layers = tap_ids_buf[0..cl.ids.len], .outputs = tap_outs_buf[0..cl.ids.len] };
        break :blk tap_spec_val;
    } else if (m.drafter) |df| blk: {
        const n_taps = df.config.target_layer_ids.len;
        for (df.config.target_layer_ids, 0..) |id, i| tap_ids_buf[i] = id;
        tap_spec_val = .{ .layers = tap_ids_buf[0..n_taps], .outputs = tap_outs_buf[0..n_taps] };
        break :blk tap_spec_val;
    } else null;
    errdefer for (&tap_outs_buf) |*a| {
        api.free(a.*);
        a.* = api.none;
    };

    const logits_2d = try m.forward(r, host_ids, .{
        .mode = mode,
        .all_logits = false,
        .vision = vis,
        .taps = tap_opt,
    });
    defer api.free(logits_2d);
    ctx.cache.step = r.cache.pos;
    if (vis_consumed > 0) ctx.vision_splice_offset += vis_consumed;

    if (auto_dflash_taps) {
        const n_taps = m.drafter.?.config.target_layer_ids.len;
        defer for (tap_outs_buf[0..n_taps]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        try m.ingestTapsFor(r, start_pos, tap_outs_buf[0..n_taps]);
    } else if (ctx.capture_layers) |cl| {
        var converted: usize = 0;
        errdefer for (cl.out[0..converted]) |*a| {
            api.free(a.*);
            a.* = api.none;
        };
        for (0..cl.ids.len) |i| {
            const t_arr = tap_outs_buf[i];
            tap_outs_buf[i] = api.none;
            defer api.free(t_arr);
            if (t_arr.ctx != null) {
                const tsh = api.getShape(t_arr);
                cl.out[i] = try api.reshape(t_arr, &.{ 1, tsh[0], tsh[1] });
                converted = i + 1;
            }
        }
    }

    if (mode == .skip_head) {
        return api.zeros(&.{ 1, 1, 1 }, .float32);
    }
    const lsh = api.getShape(logits_2d);
    return api.reshape(logits_2d, &.{ 1, lsh[0], lsh[1] });
}

fn testPutBf16(al: std.mem.Allocator, w: *trunk.Weights, key: []const u8, shape: []const c_int, seed: u64, scale: f32) !void {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const host = try al.alloc(f32, count);
    defer al.free(host);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (host) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
    const f32_a = try api.newData(host.ptr, shape, .float32);
    defer api.free(f32_a);
    const bf_a = try api.astype(f32_a, .bfloat16);
    errdefer api.free(bf_a);
    const k_dup = try al.dupe(u8, key);
    errdefer al.free(k_dup);
    try w.map.put(k_dup, bf_a);
}

fn testMakeBf16Arr(al: std.mem.Allocator, shape: []const c_int, seed: u64, scale: f32) !Arr {
    var count: usize = 1;
    for (shape) |d| count *= @intCast(d);
    const host = try al.alloc(f32, count);
    defer al.free(host);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (host) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
    const f32_a = try api.newData(host.ptr, shape, .float32);
    defer api.free(f32_a);
    return api.astype(f32_a, .bfloat16);
}

fn testMakeBf16Lin(al: std.mem.Allocator, n: usize, k: usize, seed: u64, scale: f32) !dflash2.Linear {
    const arr = try testMakeBf16Arr(al, &.{ @intCast(n), @intCast(k) }, seed, scale);
    errdefer api.free(arr);
    return .{ .bf16 = try @import("../dense_linear.zig").Bf16Weight.init(arr) };
}

fn testMakeSynthDFlash2(al: std.mem.Allocator) !*dflash2.DFlash2Weights {
    const h: u32 = 256;
    const inter: u32 = 256;
    const n_q: u32 = 4;
    const n_kv: u32 = 2;
    const d: u32 = 64;
    const vocab: u32 = 320;

    const tl = try al.dupe(u32, &.{ 1, 3 });
    errdefer al.free(tl);
    const sl = try al.dupe(bool, &.{true});
    errdefer al.free(sl);

    const dcfg = dflash2.DFlash2Config{
        .hidden_size = h,
        .intermediate_size = inter,
        .num_hidden_layers = 1,
        .num_attention_heads = n_q,
        .num_key_value_heads = n_kv,
        .head_dim = d,
        .vocab_size = vocab,
        .rms_norm_eps = 1e-5,
        .rope_theta = 500000.0,
        .sliding_window = 32,
        .block_size = 4,
        .mask_token_id = 319,
        .conv_kernel_size = 0,
        .conv_group_size = 0,
        .selector_rank = 16,
        .selector_top_k = 4,
        .target_layer_ids = tl,
        .is_sliding = sl,
    };

    const layers = try al.alloc(dflash2.LayerWeights, 1);
    layers[0] = .{
        .is_sliding = true,
        .input_layernorm = try testMakeBf16Arr(al, &.{h}, 0xD101, 0.2),
        .post_attention_layernorm = try testMakeBf16Arr(al, &.{h}, 0xD102, 0.2),
        .q_norm = try testMakeBf16Arr(al, &.{d}, 0xD103, 0.2),
        .k_norm = try testMakeBf16Arr(al, &.{d}, 0xD104, 0.2),
        .q_proj = try testMakeBf16Lin(al, n_q * d, h, 0xD105, 0.05),
        .k_proj = try testMakeBf16Lin(al, n_kv * d, h, 0xD106, 0.05),
        .v_proj = try testMakeBf16Lin(al, n_kv * d, h, 0xD107, 0.05),
        .o_proj = try testMakeBf16Lin(al, h, n_q * d, 0xD108, 0.05),
        .gate_proj = try testMakeBf16Lin(al, inter, h, 0xD109, 0.05),
        .up_proj = try testMakeBf16Lin(al, inter, h, 0xD10A, 0.05),
        .down_proj = try testMakeBf16Lin(al, h, inter, 0xD10B, 0.05),
    };

    const ptr = try al.create(dflash2.DFlash2Weights);
    ptr.* = .{
        .config = dcfg,
        .fc = try testMakeBf16Lin(al, h, h * 2, 0xD100, 0.05),
        .hidden_norm = try testMakeBf16Arr(al, &.{h}, 0xD10C, 0.2),
        .final_norm = try testMakeBf16Arr(al, &.{h}, 0xD10D, 0.2),
        .layers = layers,
        .selector = .{
            .hidden_projection = try testMakeBf16Lin(al, 16, h, 0xD10E, 0.05),
            .predecessor_codebook = try testMakeBf16Arr(al, &.{ vocab, 16 }, 0xD10F, 0.05),
            .successor_codebook = try testMakeBf16Arr(al, &.{ vocab, 16 }, 0xD110, 0.05),
        },
        .act_dtype = .bfloat16,
    };
    return ptr;
}

test "glimmer_model: DFlash-2 verifyPlain/finishVerify/abortVerify rollback, log-odds conf, joinPlain and packed group tap sync" {
    try api.requireGpu();
    const testing = std.testing;
    const al = testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const cfg_json =
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "text_config": {
        \\    "model_type": "muse_glimmer_text",
        \\    "vocab_size": 320,
        \\    "hidden_size": 256,
        \\    "intermediate_size": 512,
        \\    "num_hidden_layers": 4,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 128,
        \\    "max_position_embeddings": 1024,
        \\    "sliding_window": 16,
        \\    "rms_norm_eps": 1e-5,
        \\    "post_norm_eps": 1e-8,
        \\    "qk_scale_factor": 3.87,
        \\    "output_multiplier": 0.19611613513818404,
        \\    "final_logit_softcapping": 20.0,
        \\    "rope_theta": 500000.0
        \\  }
        \\}
    ;
    const g_c = try cfg.Config.parseJsonText(al, cfg_json);
    var mc: ModelConfig = .{};
    g_c.applyToModelConfig(&mc);
    mc.overrides.kv_quant = .dense;

    var raw_w = trunk.Weights.init(al);
    defer raw_w.deinit();
    const p = "model.language_model";
    try testPutBf16(al, &raw_w, p ++ ".embed_tokens.weight", &.{ 320, 256 }, 0x201, 0.25);
    try testPutBf16(al, &raw_w, "lm_head.weight", &.{ 320, 256 }, 0x202, 0.1);
    try testPutBf16(al, &raw_w, p ++ ".norm.weight", &.{256}, 0x203, 0.2);
    for (0..4) |li| {
        var b1: [128]u8 = undefined;
        const lp = try std.fmt.bufPrint(&b1, "{s}.layers.{d}", .{ p, li });
        const sb: u64 = 0x2000 + li * 0x100;
        inline for (.{
            .{ "input_layernorm", 1 },
            .{ "post_attention_layernorm", 2 },
            .{ "pre_feedforward_layernorm", 3 },
            .{ "post_feedforward_layernorm", 4 },
        }) |ln| {
            var kb: [160]u8 = undefined;
            try testPutBf16(al, &raw_w, try std.fmt.bufPrint(&kb, "{s}.{s}.weight", .{ lp, ln[0] }), &.{256}, sb + ln[1], 0.1);
        }
        const projs = [_]struct { name: []const u8, n: c_int, k: c_int, off: u64 }{
            .{ .name = "self_attn.q_proj", .n = 2048, .k = 256, .off = 10 },
            .{ .name = "self_attn.gate_proj", .n = 2048, .k = 256, .off = 11 },
            .{ .name = "self_attn.k_proj", .n = 256, .k = 256, .off = 12 },
            .{ .name = "self_attn.v_proj", .n = 256, .k = 256, .off = 13 },
            .{ .name = "self_attn.o_proj", .n = 256, .k = 2048, .off = 14 },
            .{ .name = "mlp.gate_proj", .n = 512, .k = 256, .off = 15 },
            .{ .name = "mlp.up_proj", .n = 512, .k = 256, .off = 16 },
            .{ .name = "mlp.down_proj", .n = 256, .k = 512, .off = 17 },
        };
        for (projs) |pr| {
            var kb: [160]u8 = undefined;
            try testPutBf16(al, &raw_w, try std.fmt.bufPrint(&kb, "{s}.{s}.weight", .{ lp, pr.name }), &.{ pr.n, pr.k }, sb + pr.off, 0.08);
        }
    }

    // Include a dummy vision weight to verify `Model.init` preserves vision entries in `raw_w` for `loadVisionEncoder`.
    try testPutBf16(al, &raw_w, "model.vision_tower.ln_pre.weight", &.{256}, 0x204, 0.2);

    const m = try Model.init(al, &mc, &raw_w, s);
    defer m.deinit();
    try testing.expect(raw_w.get("model.vision_tower.ln_pre.weight") != null);
    try testing.expect(raw_w.get("lm_head.weight") == null);
    m.drafter = try testMakeSynthDFlash2(al);

    var r1 = Request.initFor(&g_c, .bf16);
    defer r1.deinit();
    var r2 = Request.initFor(&g_c, .bf16);
    defer r2.deinit();
    try r1.reserve(64);
    try r2.reserve(64);

    // 1. Packed prefill via `forwardGroupsAutoTaps` ingests DFlash-2 taps for both requests.
    const packed_ids = [_]u32{ 1, 10, 20, 2, 30, 40, 50 };
    const packed_emb = try m.embedNormed(&packed_ids, null);
    defer api.free(packed_emb);
    const groups = [_]Group{
        .{ .req = &r1, .rows = 3 },
        .{ .req = &r2, .rows = 4 },
    };
    const gh = try m.forwardGroupsAutoTaps(&groups, packed_emb);
    defer api.free(gh);
    try r1.cache.advance(3);
    try r2.cache.advance(4);

    const box1: *DFlash2Box = @ptrCast(@alignCast(r1.dflash.?));
    const box2: *DFlash2Box = @ptrCast(@alignCast(r2.dflash.?));
    try testing.expectEqual(@as(u32, 3), box1.state.abs_pos);
    try testing.expectEqual(@as(u32, 4), box2.state.abs_pos);

    // 2. `draftBlock` returns log-odds confidence (negative for low-prob random logits) and never advances KV.
    var draft = try m.draftBlock(&r1, 5, 3, 0.0, null);
    defer draft.deinit();
    try testing.expectEqual(@as(usize, 4), draft.ids.len);
    try testing.expectEqual(@as(u32, 5), draft.ids[0]);
    try testing.expectEqual(@as(usize, 3), draft.conf.len);
    for (draft.conf) |c| {
        try testing.expect(std.math.isFinite(c));
        // With 320 random classes, max softmax prob << 0.5, so log-odds must be strictly negative!
        try testing.expect(c < 0.0);
    }
    try testing.expectEqual(@as(u32, 3), box1.state.abs_pos);

    // 3. `verifyPlain` opens a 1-row verify frame so `finishVerify(0)` commits cleanly (P0 fix).
    const vp_logits = try m.verifyPlain(&r1, 5);
    defer api.free(vp_logits);
    try testing.expectEqualSlices(c_int, &.{ 1, 1, 320 }, api.getShape(vp_logits));
    try testing.expectEqual(@as(?usize, 3), r1.verify_start_pos);
    try testing.expectEqual(@as(usize, 4), r1.cache.pos);
    try testing.expectEqual(@as(u32, 3), box1.state.abs_pos);
    try m.finishVerify(&r1, 0);
    try testing.expectEqual(@as(?usize, null), r1.verify_start_pos);
    try testing.expectEqual(@as(usize, 4), r1.cache.pos);
    try testing.expectEqual(@as(u32, 4), box1.state.abs_pos);

    // 4. `verifyBlock` + out-of-range `finishVerify` returns error while preserving `verify_start_pos` for `abortVerify`.
    const vb_err_logits = try m.verifyBlock(&r1, &.{ 5, 6, 7, 8 });
    defer api.free(vb_err_logits);
    try testing.expectEqual(@as(usize, 8), r1.cache.pos);
    try @import("../test_expect.zig").expectError(error.InvalidGlimmerInput, m.finishVerify(&r1, 99));
    try testing.expectEqual(@as(?usize, 4), r1.verify_start_pos);
    m.abortVerify(&r1);
    try testing.expectEqual(@as(?usize, null), r1.verify_start_pos);
    try testing.expectEqual(@as(usize, 4), r1.cache.pos);
    try testing.expectEqual(@as(u32, 4), box1.state.abs_pos);

    // 5. `verifyBlock` + partial accept `finishVerify(2)` keeps 3 rows (anchor + 2 accepted) in both target & drafter KV.
    const vb_ok_logits = try m.verifyBlock(&r1, &.{ 5, 6, 7, 8 });
    defer api.free(vb_ok_logits);
    try m.finishVerify(&r1, 2);
    try testing.expectEqual(@as(usize, 7), r1.cache.pos);
    try testing.expectEqual(@as(u32, 7), box1.state.abs_pos);

    // 6. `joinPlain` keeps DFlash-2 KV in sync with target KV across all joined requests.
    const jl = try m.joinPlain(&.{ &r1, &r2 }, &.{ 10, 11 });
    defer api.free(jl);
    try testing.expectEqual(@as(usize, 8), r1.cache.pos);
    try testing.expectEqual(@as(u32, 8), box1.state.abs_pos);
    try testing.expectEqual(@as(usize, 5), r2.cache.pos);
    try testing.expectEqual(@as(u32, 5), box2.state.abs_pos);

    // 7. Resetting DFlash-2 state (as prefix restore does) realigns `abs_pos` cleanly with zero stale KV.
    box1.state.reset(2);
    r1.cache.pos = 2;
    try testing.expectEqual(@as(u32, 2), box1.state.abs_pos);
    try testing.expectEqual(@as(u32, 0), box1.state.cachedLen());
    var draft_after_reset = try m.draftBlock(&r1, 9, 2, 0.0, null);
    defer draft_after_reset.deinit();
    try testing.expectEqual(@as(usize, 3), draft_after_reset.ids.len);
    try testing.expectEqual(@as(u32, 2), box1.state.abs_pos);

    // 8. End-to-end speculative tree verify + non-contiguous KV/tap compaction matches serial token-by-token forward!
    {
        var r_ser = Request.initFor(&g_c, .sym_i8_gs16);
        defer r_ser.deinit();
        var r_tree = Request.initFor(&g_c, .sym_i8_gs16);
        defer r_tree.deinit();
        try r_ser.reserve(64);
        try r_tree.reserve(64);

        const prefix = [_]u32{ 1, 10, 20, 30 };
        const p_emb = try m.embedNormed(&prefix, null);
        defer api.free(p_emb);
        for ([_]*Request{ &r_ser, &r_tree }) |req| {
            const g_p = [_]Group{.{ .req = req, .rows = prefix.len }};
            const ph = try m.forwardGroupsAutoTaps(&g_p, p_emb);
            defer api.free(ph);
            try req.cache.advance(prefix.len);
        }

        // Branching 6-node tree: 0 -> {1, 3}; 1 -> {2}; 3 -> {4}; 4 -> {5}. Accept non-contiguous branch [0, 3, 4, 5]!
        var tree: types.TreeMeta = .{ .len = 6 };
        const parents = [_]u8{ 0, 0, 1, 0, 3, 4 };
        tree.parent[0] = 0;
        tree.depth[0] = 0;
        tree.anc_mask[0] = 1;
        for (1..tree.len) |i| {
            tree.parent[i] = parents[i];
            tree.depth[i] = tree.depth[parents[i]] + 1;
            tree.anc_mask[i] = tree.anc_mask[parents[i]] | (@as(u16, 1) << @intCast(i));
        }
        try tree.validate();
        const tree_ids = [_]u32{ 5, 11, 12, 13, 14, 15 };
        const accept_path = [_]u32{ 0, 3, 4, 5 };
        const accept_toks = [_]u32{ 5, 13, 14, 15 };

        const tree_logits = try m.verifyTree(&r_tree, &tree_ids, tree);
        defer api.free(tree_logits);
        const tl_data = try al.dupe(f32, try api.data(f32, tree_logits));
        defer al.free(tl_data);

        // Run identical serial steps on `r_ser` (including DFlash-2 tap ingestion) and compare every accepted row's logits.
        const vocab: usize = 320;
        for (accept_toks, accept_path) |tok, row_idx| {
            const ser_l = try m.verifyPlain(&r_ser, tok);
            defer api.free(ser_l);
            const sl_data = try api.data(f32, ser_l);
            const got_row = tl_data[row_idx * vocab ..][0..vocab];
            var max_diff: f32 = 0.0;
            for (sl_data, got_row) |sv, gv| max_diff = @max(max_diff, @abs(sv - gv));
            try testing.expect(max_diff < 5e-3);
            try m.finishVerify(&r_ser, 0);
        }

        // Compact `r_tree` along `[0, 3, 4, 5]` and verify subsequent target forward + DFlash-2 draft parity!
        try m.finishVerifyTree(&r_tree, &accept_path);
        try testing.expectEqual(r_ser.cache.pos, r_tree.cache.pos);
        const bs_ser: *DFlash2Box = @ptrCast(@alignCast(r_ser.dflash.?));
        const bs_tree: *DFlash2Box = @ptrCast(@alignCast(r_tree.dflash.?));
        try testing.expectEqual(bs_ser.state.abs_pos, bs_tree.state.abs_pos);

        const next_ser = try m.verifyPlain(&r_ser, 42);
        defer api.free(next_ser);
        const next_tree = try m.verifyPlain(&r_tree, 42);
        defer api.free(next_tree);
        const ns_data = try api.data(f32, next_ser);
        const nt_data = try api.data(f32, next_tree);
        var next_diff: f32 = 0.0;
        for (ns_data, nt_data) |sv, gv| next_diff = @max(next_diff, @abs(sv - gv));
        try testing.expect(next_diff < 5e-3);
        try m.finishVerify(&r_ser, 0);
        try m.finishVerify(&r_tree, 0);

        var d_ser = try m.draftBlock(&r_ser, 43, 3, 0.0, null);
        defer d_ser.deinit();
        var d_tree = try m.draftBlock(&r_tree, 43, 3, 0.0, null);
        defer d_tree.deinit();
        try testing.expectEqualSlices(u32, d_ser.ids, d_tree.ids);

        // Verify drafterTapLayers reports the loaded drafter's exact target_layer_ids.
        var tap_buf: [types.max_tap_layers]usize = undefined;
        const n_taps = m.drafterTapLayers(&tap_buf);
        try testing.expectEqual(@as(usize, 2), n_taps);
        try testing.expectEqualSlices(usize, &.{ 1, 3 }, tap_buf[0..n_taps]);
    }
}

test "glimmer_model: host contracts for 0-SWA Request.initFor cache.spec and mlx-vlm language_model.lm_head isTextKey" {
    const testing = std.testing;
    const g_load = @import("glimmer_load.zig");
    try testing.expect(g_load.isTextKey("language_model.lm_head.weight"));
    try testing.expect(g_load.isTextKey("language_model.lm_head.weight_packed"));

    var c: Config = .{
        .num_hidden_layers = 16,
        .layer_types = @splat(.full),
    };
    c.rebuildSlotIndex();
    try c.validate();
    const r = Request.initFor(&c, .sym_i8_gs16);
    try testing.expectEqual(@as(u16, 0), r.cache.spec.swa_count);
    try testing.expectEqual(@as(u16, 16), r.cache.spec.full_count);
    try testing.expectEqual(@as(usize, 0), r.cache.swaConst().len);
    try testing.expectEqual(@as(usize, 16), r.cache.globalConst().len);

    // Model.validateDrafterConfig rejects oversized block_size (> dflash2_max_block), out-of-vocab mask,
    // and selector vocab mismatch cleanly at load time.
    const expectError = @import("../test_expect.zig").expectError;
    const al = testing.allocator;
    const target_c: Config = .{ .num_hidden_layers = 8, .hidden_size = 256, .vocab_size = 320 };
    var ok_df = try dflash2.DFlash2Config.parseFromJson(al,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":320,"rms_norm_eps":1e-5,"dflash_config":{"block_size":16,"mask_token_id":319,"target_layer_ids":[1,5]}}
    );
    defer ok_df.deinit(al);
    try Model.validateDrafterConfig(&target_c, &ok_df);

    var big_block = try dflash2.DFlash2Config.parseFromJson(al,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":320,"rms_norm_eps":1e-5,"dflash_config":{"block_size":32,"mask_token_id":319,"target_layer_ids":[1,5]}}
    );
    defer big_block.deinit(al);
    try expectError(error.InvalidDFlash2Config, Model.validateDrafterConfig(&target_c, &big_block));

    var bad_mask = try dflash2.DFlash2Config.parseFromJson(al,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":1000,"rms_norm_eps":1e-5,"dflash_config":{"block_size":16,"mask_token_id":500,"target_layer_ids":[1,5]}}
    );
    defer bad_mask.deinit(al);
    try expectError(error.InvalidDFlash2Config, Model.validateDrafterConfig(&target_c, &bad_mask));

    var small_sel = try dflash2.DFlash2Config.parseFromJson(al,
        \\{"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"vocab_size":200,"rms_norm_eps":1e-5,"dflash_config":{"block_size":16,"mask_token_id":199,"selector_rank":16,"selector_top_k":4,"target_layer_ids":[1,5]}}
    );
    defer small_sel.deinit(al);
    try expectError(error.DFlash2SelectorVocabMismatch, Model.validateDrafterConfig(&target_c, &small_sel));
}

test "glimmer_model: mlx-vlm lm_head, tie_word_embeddings, un-softcapped output_multiplier, 0-SWA reserve, and group guards" {
    try api.requireGpu();
    const testing = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const al = testing.allocator;
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    // 1. 0-SWA config with 16 full layers (> default 13): reserve + residentBytes + deinit must stay synced with zero leaks!
    {
        var c0: Config = .{
            .vocab_size = 320,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 16,
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
            .layer_types = @splat(.full),
        };
        c0.rebuildSlotIndex();
        try c0.validate();
        var r0 = Request.initFor(&c0, .sym_i8_gs16);
        defer r0.deinit();
        try r0.reserve(32);
        try testing.expectEqual(@as(u16, 0), r0.cache.spec.swa_count);
        try testing.expectEqual(@as(u16, 16), r0.cache.spec.full_count);
        try testing.expectEqual(@as(u64, 16 * 256 * 576), r0.residentBytes());
    }

    // 2. mlx-vlm layout (`language_model.model.*` + `language_model.lm_head.*`) AND `tie_word_embeddings: true` + `final_logit_softcapping: 0.0`!
    const buildMlxVlmWeights = struct {
        fn build(alloc: std.mem.Allocator, include_lm_head: bool) !trunk.Weights {
            var raw = trunk.Weights.init(alloc);
            errdefer raw.deinit();
            const p = "language_model.model";
            try testPutBf16(alloc, &raw, p ++ ".embed_tokens.weight", &.{ 320, 256 }, 0x301, 0.25);
            if (include_lm_head) {
                try testPutBf16(alloc, &raw, "language_model.lm_head.weight", &.{ 320, 256 }, 0x302, 0.1);
            }
            try testPutBf16(alloc, &raw, p ++ ".norm.weight", &.{256}, 0x303, 0.2);
            var b1: [128]u8 = undefined;
            const lp = try std.fmt.bufPrint(&b1, "{s}.layers.0", .{p});
            inline for (.{
                .{ "input_layernorm", 1 },
                .{ "post_attention_layernorm", 2 },
                .{ "pre_feedforward_layernorm", 3 },
                .{ "post_feedforward_layernorm", 4 },
            }) |ln| {
                var kb: [160]u8 = undefined;
                try testPutBf16(alloc, &raw, try std.fmt.bufPrint(&kb, "{s}.{s}.weight", .{ lp, ln[0] }), &.{256}, 0x3000 + ln[1], 0.1);
            }
            const projs = [_]struct { name: []const u8, n: c_int, k: c_int, off: u64 }{
                .{ .name = "self_attn.q_proj", .n = 2048, .k = 256, .off = 10 },
                .{ .name = "self_attn.gate_proj", .n = 2048, .k = 256, .off = 11 },
                .{ .name = "self_attn.k_proj", .n = 256, .k = 256, .off = 12 },
                .{ .name = "self_attn.v_proj", .n = 256, .k = 256, .off = 13 },
                .{ .name = "self_attn.o_proj", .n = 256, .k = 2048, .off = 14 },
                .{ .name = "mlp.gate_proj", .n = 512, .k = 256, .off = 15 },
                .{ .name = "mlp.up_proj", .n = 512, .k = 256, .off = 16 },
                .{ .name = "mlp.down_proj", .n = 256, .k = 512, .off = 17 },
            };
            for (projs) |pr| {
                var kb: [160]u8 = undefined;
                try testPutBf16(alloc, &raw, try std.fmt.bufPrint(&kb, "{s}.{s}.weight", .{ lp, pr.name }), &.{ pr.n, pr.k }, 0x3000 + pr.off, 0.08);
            }
            return raw;
        }
    }.build;

    const cfg_mlx =
        \\{"model_type":"muse_glimmer","text_config":{
        \\  "vocab_size":320,"hidden_size":256,"intermediate_size":512,"num_hidden_layers":1,
        \\  "num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"sliding_window":16,
        \\  "output_multiplier":0.25,"final_logit_softcapping":0.0,"tie_word_embeddings":true
        \\}}
    ;
    const g_c = try cfg.Config.parseJsonText(al, cfg_mlx);
    var mc: ModelConfig = .{};
    g_c.applyToModelConfig(&mc);
    mc.overrides.kv_quant = .dense;

    // 2a. Loads `language_model.lm_head.weight` cleanly.
    {
        var raw_w = try buildMlxVlmWeights(al, true);
        defer raw_w.deinit();
        const m = try Model.init(al, &mc, &raw_w, s);
        defer m.deinit();

        // With final_logit_softcapping == 0.0 and output_multiplier == 0.25, lmHead(h, false) == 0.25 * lmHead(h, true).
        const h = try m.embedNormed(&.{ 1, 2 }, null);
        defer api.free(h);
        const raw_l = try m.lmHead(h, true);
        defer api.free(raw_l);
        const scaled_l = try m.lmHead(h, false);
        defer api.free(scaled_l);
        const r_data = try api.data(f32, raw_l);
        const s_data = try api.data(f32, scaled_l);
        for (r_data, s_data) |rv, sv| {
            try testing.expectApproxEqAbs(rv * 0.25, sv, 1e-5);
        }

        // Unreserved request in forwardGroupsRaw is rejected cleanly (no GPU OOB).
        var unres = Request.initFor(&g_c, .bf16);
        defer unres.deinit();
        try expectError(error.GlimmerContextExceeded, m.forwardGroupsRaw(&.{.{ .req = &unres, .rows = 2 }}, h, null));

        // Duplicate request in forwardGroupsRaw / joinPlain is rejected cleanly.
        try unres.reserve(16);
        try expectError(error.InvalidGlimmerInput, m.forwardGroupsRaw(&.{
            .{ .req = &unres, .rows = 1 },
            .{ .req = &unres, .rows = 1 },
        }, h, null));
        try expectError(error.InvalidGlimmerInput, m.joinPlain(&.{ &unres, &unres }, &.{ 1, 2 }));
    }

    // 2b. `tie_word_embeddings: true` falls back to retaining `embed_tokens` when `lm_head` is omitted.
    {
        var raw_w = try buildMlxVlmWeights(al, false);
        defer raw_w.deinit();
        const m = try Model.init(al, &mc, &raw_w, s);
        defer m.deinit();
        var req = Request.initFor(&g_c, .bf16);
        defer req.deinit();
        const logits = try m.forward(&req, &.{ 1, 2 }, .{ .mode = .logits });
        defer api.free(logits);
        try testing.expectEqualSlices(c_int, &.{ 1, 320 }, api.getShape(logits));
    }
}

test "glimmer_model: PhaseGuard tags untagged passes without overriding active caller phases" {
    const testing = std.testing;
    const saved_outer = api.engine.setPassPhase(.{});
    defer _ = api.engine.setPassPhase(saved_outer);

    // Untagged (.other) -> sets .decode, then restores .other on end().
    {
        const g = PhaseGuard.begin(.{ .kind = .decode, .active_slots = 1, .total_rows = 1 });
        defer g.end();
        try testing.expect(g.restore);
        const cur = api.engine.setPassPhase(.{});
        _ = api.engine.setPassPhase(cur);
        try testing.expectEqual(api.engine.PassPhase.Kind.decode, cur.kind);
        try testing.expectEqual(@as(u16, 1), cur.active_slots);
        try testing.expectEqual(@as(u16, 1), cur.total_rows);
    }
    const after_decode = api.engine.setPassPhase(.{});
    _ = api.engine.setPassPhase(after_decode);
    try testing.expectEqual(api.engine.PassPhase.Kind.other, after_decode.kind);

    // Active caller phase (.mtp_verify) -> preserved untouched.
    _ = api.engine.setPassPhase(.{ .kind = .mtp_verify, .active_slots = 1, .total_rows = 8, .verify_rows = 8 });
    {
        const g = PhaseGuard.begin(.{ .kind = .prefill, .active_slots = 1, .total_rows = 8 });
        defer g.end();
        try testing.expect(!g.restore);
        const cur = api.engine.setPassPhase(.{});
        _ = api.engine.setPassPhase(cur);
        try testing.expectEqual(api.engine.PassPhase.Kind.mtp_verify, cur.kind);
        try testing.expectEqual(@as(u16, 8), cur.verify_rows);
    }
    const after_verify = api.engine.setPassPhase(.{});
    _ = api.engine.setPassPhase(after_verify);
    try testing.expectEqual(api.engine.PassPhase.Kind.mtp_verify, after_verify.kind);

    var r1 = Request{};
    var r2 = Request{};
    const dec_pp = groupPassPhase(&.{ .{ .req = &r1, .rows = 1 }, .{ .req = &r2, .rows = 1 } });
    try testing.expectEqual(api.engine.PassPhase.Kind.decode, dec_pp.kind);
    try testing.expectEqual(@as(u16, 2), dec_pp.active_slots);
    try testing.expectEqual(@as(u16, 2), dec_pp.total_rows);

    const pre_pp = groupPassPhase(&.{ .{ .req = &r1, .rows = 1 }, .{ .req = &r2, .rows = 4 } });
    try testing.expectEqual(api.engine.PassPhase.Kind.prefill, pre_pp.kind);
    try testing.expectEqual(@as(u16, 2), pre_pp.active_slots);
    try testing.expectEqual(@as(u16, 5), pre_pp.total_rows);
}
