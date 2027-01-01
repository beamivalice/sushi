//! Shared mechanical plumbing mixins (`CoolerArchKit`) for modern Sushi Cooler architectures:
//! - `CatalogLoader` (re-exported from MLX-free `arch/catalog_loader.zig`) + `CatalogWeights` + `UbenchMarks`
//! - `PlanHost`: shared `arch.zig` runtime/plan/sample/forward mechanical face
//! - `PlanExec`: shared `*_plan.zig` arena dispatch, joined-tick guards, warm-spec dedup, and expert-rate hashing
//! - `CoolerDrafter`: shared `*_drafter.zig` `drafter_round.Rounds(Hooks)` & group-verify wiring
//! - `CoolerSched`: shared `*_sched.zig` `SeatedPrefix`, `JoinedForward`, and `group_sched.Runtime(GroupTraits)` glue
//!
//! Model-specific forward math, attention/MoE kernels, vision towers, chat templates, and memory bill math
//! remain 100% per-architecture.
const std = @import("std");
const build_options = @import("build_options");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const weights_where = @import("../weights_where.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const trunk_mod = @import("../trunk.zig");
const model_handle = @import("../model_handle.zig");
const sampler = @import("../sampler.zig");
const spec_types = @import("../spec_types.zig");
const drafter_round = @import("../drafter_round.zig");
const round_meter = @import("../round_meter.zig");
const generate = @import("../generate.zig");
const pc = @import("../prefix_cache_client.zig");
const prefill_plan = @import("../prefill_plan.zig");
const group_policy = @import("../group_spec_policy.zig");
const group_sched = @import("../group_sched.zig");
const io_util = @import("../io_util.zig");
const manifest = @import("../pipeline_manifest.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const plan_trace = @import("../tensor/plan/plan_trace.zig");
const core = @import("../tensor/core.zig");
const arch_host = @import("host.zig");
const arch_prefix = @import("prefix.zig");
const arch_sched = @import("sched_types.zig");
const tp = @import("../tp_types.zig");
const exl3 = @import("sushi_trellis");

fn tpCanLead() bool {
    return tp.canLeadLive();
}

inline fn reqIdFor(req: anytype) tp.TpReqId {
    const ptr = switch (@typeInfo(@TypeOf(req))) {
        .optional => req orelse return tp.TpReqId.fromU64(0),
        else => req,
    };
    const T = @TypeOf(ptr);
    if (comptime @typeInfo(T) == .pointer) {
        if (comptime @hasField(@typeInfo(T).pointer.child, "is_own")) {
            if (ptr.is_own) return tp.TpReqId.fromU64(0);
        }
    }
    return tp.TpReqId.fromPtr(ptr);
}

inline fn markTpLed(req: anytype) void {
    const ptr = switch (@typeInfo(@TypeOf(req))) {
        .optional => req orelse return,
        else => req,
    };
    const T = @TypeOf(ptr);
    if (comptime @typeInfo(T) == .pointer) {
        const Child = @typeInfo(T).pointer.child;
        if (comptime @hasField(Child, "tp_led")) {
            if (comptime @hasField(Child, "is_own")) {
                if (ptr.is_own) return;
            }
            ptr.tp_led = true;
        }
    }
}

pub const catalog_loader = @import("catalog_loader.zig");
pub const Bucket = catalog_loader.Bucket;
pub const CatalogLoader = catalog_loader.CatalogLoader;
pub const withCatalog = catalog_loader.withCatalog;
pub const shipsHead = catalog_loader.shipsHead;

const Trunk = trunk_mod.Trunk;
const ForwardCtx = model_handle.ForwardCtx;
const ModelConfig = model_mod.ModelConfig;
const CheckpointCatalog = catalog_mod.CheckpointCatalog;
const TensorEntry = catalog_mod.TensorEntry;
const Generator = generate.Generator;
const Slot = arch_sched.SlotView;
const BatchCtx = arch_sched.BatchCtx;
const GemmScope = exl3.linear.GemmScope;
const ArenaHost = plan_host.arena_host.ArenaHost;

/// Shared `weightsFromCatalog` + `weights` loader using `CatalogLoader(Spec)`.
pub fn CatalogWeights(comptime Spec: type) type {
    const Loader = CatalogLoader(Spec);
    return struct {
        const Keep = struct {
            config: *const ModelConfig,
            vision: bool,
            mtp: bool,
            unknown: usize = 0,
        };

        fn keeps(key: []const u8, k: *Keep) bool {
            const own = Spec.ownConfig(k.config) orelse {
                k.unknown += 1;
                return false;
            };
            return Loader.keptWith(own, k.config.expert_streaming, k.vision, k.mtp, key) catch {
                log.err(Spec.log_name ++ ": the pack holds {s}, a tensor the release does not ship\n", .{key});
                k.unknown += 1;
                return false;
            };
        }

        fn isTransient(entry: *const TensorEntry, k: *Keep) bool {
            return Spec.isTransientEntry(entry, k.config);
        }

        pub fn weightsFromCatalog(
            allocator: std.mem.Allocator,
            catalog: *const CheckpointCatalog,
            config: *const ModelConfig,
            load_vision: bool,
        ) !model_weights.Weights {
            var k: Keep = .{
                .config = config,
                .vision = load_vision and config.has_vision,
                .mtp = Spec.drafterOn(config),
            };
            var w = try weights_where.loadWhereFromCatalogWithTransient(Spec.load_tag, allocator, catalog, &k, keeps, isTransient);
            errdefer w.deinit();
            if (k.unknown > 0) return Spec.UnknownErr;
            return w;
        }

        pub fn weights(
            io: std.Io,
            allocator: std.mem.Allocator,
            model_dir: []const u8,
            config: *const ModelConfig,
            load_vision: bool,
        ) !?model_weights.Weights {
            const Ctx = struct { allocator: std.mem.Allocator, config: *const ModelConfig, load_vision: bool };
            return try withCatalog(io, allocator, model_dir, Ctx{
                .allocator = allocator,
                .config = config,
                .load_vision = load_vision,
            }, struct {
                fn run(cat: *const CheckpointCatalog, ctx: Ctx) !model_weights.Weights {
                    return weightsFromCatalog(ctx.allocator, cat, ctx.config, ctx.load_vision);
                }
            }.run);
        }
    };
}

/// Shared `ubenchMark` / `ubenchRollback` / `ubenchDropMark` hooks for Cooler architectures
/// whose model owns `lendOwn()`, `mark()`, `rollbackTo()`, and `dropMark()`.
pub fn UbenchMarks(comptime Spec: type) type {
    const StateT = Spec.state_mod.State;
    return struct {
        pub fn ubenchMark(xfm: *Trunk) !bool {
            const st = xfm.arch_state.getMut(StateT) orelse return false;
            const m = st.model orelse return false;
            const own: ?Spec.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
            defer if (own) |l| l.end();
            if (st.ubench_mark) |*old| {
                m.dropMark(old);
                st.ubench_mark = null;
            }
            st.ubench_mark = try m.mark();
            return true;
        }

        pub fn ubenchRollback(xfm: *Trunk, ctx: *ForwardCtx) !void {
            const st = xfm.arch_state.getMut(StateT) orelse return Spec.ModelMissingErr;
            const m = st.model orelse return Spec.ModelMissingErr;
            const own: ?Spec.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
            defer if (own) |l| l.end();
            const mk = &(st.ubench_mark orelse return Spec.PointMismatchErr);
            try m.rollbackTo(mk, &.{});
            ctx.cache.step = m.reqConst().pos;
        }

        pub fn ubenchDropMark(xfm: *Trunk) void {
            const st = xfm.arch_state.getMut(StateT) orelse return;
            if (st.ubench_mark) |*mk| {
                if (st.model) |m| {
                    const own: ?Spec.Model.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
                    defer if (own) |l| l.end();
                    m.dropMark(mk);
                }
                st.ubench_mark = null;
            }
        }
    };
}

/// Shared `arch.zig` mechanical sample-plan, `forwardIds`, `lmHeadForDraft`, and `ownsModuleDecodeState` face.
/// Usable by any Cooler arch whose model lives at `xfm.arch_state.get(Spec.state_mod.State).?.model`.
pub fn SampleAndForwardHost(comptime Spec: type) type {
    const StateT = Spec.state_mod.State;
    const sample_plan = Spec.sample_plan;
    const serves_field = if (@hasDecl(Spec, "serves_field")) Spec.serves_field else "serves_requests";

    return struct {
        fn modelOf(xfm: *Trunk) @FieldType(StateT, "model") {
            const st = xfm.arch_state.get(StateT) orelse return null;
            return st.model;
        }

        pub fn sampleBegin(xfm: *Trunk, mix: sampler.Mix) !bool {
            const m = modelOf(xfm) orelse return false;
            return sample_plan.begin(m, mix);
        }

        pub fn sampleToken(xfm: *Trunk, lazy: mlx.mlx_array) !mlx.mlx_array {
            return sample_plan.token(modelOf(xfm).?, lazy);
        }

        pub fn sampleForced(xfm: *Trunk, id: u32) !?mlx.mlx_array {
            const m = modelOf(xfm) orelse return null;
            return sample_plan.forced(m, id);
        }

        pub fn sampleEnd(xfm: *Trunk) !void {
            return sample_plan.end(modelOf(xfm).?);
        }

        pub fn sampleFail(xfm: *Trunk) void {
            sample_plan.fail(modelOf(xfm).?);
        }

        pub fn forwardIds(xfm: *Trunk, ids: []const i32) !?mlx.mlx_array {
            const m = modelOf(xfm) orelse return null;
            if (m.plans == null) return null;
            return try m.idsInput(ids);
        }

        pub fn lmHeadForDraft(xfm: *Trunk, x: mlx.mlx_array) !mlx.mlx_array {
            _ = .{ xfm, x };
            return error.DraftHeadUnsupported;
        }

        pub fn ownsModuleDecodeState(xfm: *Trunk) bool {
            const m = modelOf(xfm) orelse return true;
            return !@field(m, serves_field);
        }
    };
}

/// Broadcasts `.prefill` (carrying clamped `reserve_goal`) BEFORE Rank 0 allocates KV stores so
/// all TP ranks run `reserveFor` in parallel instead of serializing cold-peer allocation behind L0.
/// If Rank 0 fails in `reserve` or `run` after followers have already been woken, `markLost` fires
/// so peers abort promptly instead of waiting 180s in the first collective.
pub fn runPrefillWithParallelReserve(comptime Hooks: type, h: Hooks, reserve_goal: usize) !Hooks.Out {
    var tp_led = false;
    if (h.canLead()) {
        try h.leadPrefill(@intCast(@min(reserve_goal, std.math.maxInt(u32))));
        tp_led = true;
    }
    if (reserve_goal > 0) {
        h.reserve(reserve_goal) catch |err| {
            if (tp_led) h.markLost(err);
            return err;
        };
    }
    return h.run() catch |err| {
        if (tp_led) h.markLost(err);
        return err;
    };
}

/// Shared `arch.zig` mechanical lifecycle, plan-arena/build/warm, sample-plan, and forward framing
/// for Cooler-only architectures (`PlanHost`).
pub fn PlanHost(comptime Spec: type) type {
    const plan_mod = Spec.plan_mod;
    const state_mod = Spec.state_mod;
    const StateT = state_mod.State;
    const ModelT = Spec.Model;
    const SampleHost = SampleAndForwardHost(Spec);

    return struct {
        pub const sampleBegin = SampleHost.sampleBegin;
        pub const sampleToken = SampleHost.sampleToken;
        pub const sampleForced = SampleHost.sampleForced;
        pub const sampleEnd = SampleHost.sampleEnd;
        pub const sampleFail = SampleHost.sampleFail;
        pub const forwardIds = SampleHost.forwardIds;
        pub const lmHeadForDraft = SampleHost.lmHeadForDraft;
        pub const ownsModuleDecodeState = SampleHost.ownsModuleDecodeState;

        pub fn deinit(xfm: *Trunk) void {
            if (xfm.arch_state.getMut(StateT)) |st| st.deinit(xfm.allocator);
            arch_host.deinitHost(xfm);
        }

        pub fn resetCache(xfm: *Trunk) !void {
            if (xfm.arch_state.getMut(StateT)) |st| {
                state_mod.dropVerify(st, false);
                if (st.model) |m| {
                    const own: ?ModelT.Lent = if (m.serves_requests and m.bound == null) m.lendOwn() else null;
                    defer if (own) |l| l.end();
                    m.reset();
                }
            }
            return arch_host.resetHost(xfm);
        }

        pub fn planArena(xfm: *Trunk, chunk: u32) !?u64 {
            const st = xfm.arch_state.get(StateT) orelse return null;
            const m = st.model orelse return null;
            const p = m.recorded orelse m.plans orelse return null;
            return p.billedArenaBytesWith(try plan_mod.regionAt(m, p, @min(chunk, p.reach)));
        }

        pub fn planBuild(xfm: *Trunk, comptime planRecordFn: anytype) !void {
            const st = xfm.arch_state.get(StateT) orelse return Spec.ModelMissingErr;
            const m = st.model orelse return Spec.ModelMissingErr;
            if (m.plans != null) return;
            try planRecordFn(xfm, null);
            const p = m.recorded.?;
            try plan_mod.makeArena(m, p, @min(prefill_plan.widestPrefillWidth(&xfm.config), p.reach));
            if (p.envelope_dirty) Spec.saveEnvelope(m, p);
            m.recorded = null;
            m.plans = p;
        }

        pub fn warmDryPipelines(xfm: *Trunk, chunk: u32, beside: u32) !bool {
            const st = xfm.arch_state.get(StateT) orelse return false;
            const m = st.model orelse return false;
            return plan_mod.makeWarmPipelines(m, xfm.allocator, chunk, beside);
        }

        /// Shared forward framing: enters per-request scope, resets on step 0, checks pos/shape,
        /// transfers token ids to host, wakes TP followers with `reserve_tokens` BEFORE reserving
        /// Rank 0 request capacity so all TP ranks allocate KV stores in parallel, drives `plan_mod.run`
        /// inside `expert_stream` begin/finish, updates vision splice offset, runs optional post-forward
        /// drafter priming, and reshapes `.last` logits to `[1, 1, vocab]`.
        pub fn forward(xfm: *Trunk, ctx: *ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
            const st = xfm.arch_state.get(StateT) orelse return Spec.ModelMissingErr;
            const m = st.model orelse return Spec.ModelMissingErr;
            const scope = m.enterForward(state_mod.requestOf(ctx));
            defer scope.endForward();
            const r = m.req();
            if (ctx.cache.step == 0) {
                state_mod.dropVerifyReq(m, r, false);
                try Spec.resetColdRequest(m, r, ctx.cache.config);
            }
            if (r.pos != ctx.cache.step) return Spec.CachePositionMismatchErr;
            const shape = mlx.getShape(ids);
            if (shape.len != 2 or shape[0] != 1) return Spec.InvalidInputErr;
            const n: usize = @intCast(shape[1]);
            const reserve_goal: usize = if (comptime @hasDecl(Spec, "reserveGoal"))
                Spec.reserveGoal(m, r, ctx.cache.end_tokens, n)
            else if (ctx.cache.end_tokens > 0)
                @max(ctx.cache.end_tokens, r.pos + n)
            else if (comptime @hasDecl(Spec, "reserveWhenPlanned"))
                (if (m.plans != null and r.needsReserve(r.pos + n)) @max(r.reach, r.pos + n) else 0)
            else
                0;
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_astype(&flat, ids, .uint32, xfm.s));
            try mlx.check(mlx.mlx_array_eval(flat));
            const host = (mlx.mlx_array_data_uint32(flat) orelse return Spec.InvalidInputErr)[0..n];
            if (tp.isLost()) return error.TpLost;
            const vision: ?ModelT.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
            const spliced = if (vision) |v| m.splicesImage(host, v) else false;
            const req_opt = state_mod.requestOf(ctx);
            const flags: u32 = if (ctx.cache.step == 0) tp.rpc.prefill_flag_reset else 0;

            var want_prime: usize = 0;
            defer if (comptime @hasDecl(Spec, "clearPrime")) Spec.clearPrime(m);

            const RunHooks = struct {
                pub const Out = mlx.mlx_array;
                xfm: *Trunk,
                m: *ModelT,
                req_opt: @TypeOf(req_opt),
                host: []const u32,
                vision: ?ModelT.VisionRows,
                spliced: bool,
                flags: u32,
                prefill_rest: usize,
                skip_lm_head: bool,
                want_prime: *usize,

                pub fn canLead(_: @This()) bool {
                    return tpCanLead();
                }

                pub fn leadPrefill(self: @This(), reserve_u32: u32) !void {
                    markTpLed(self.req_opt);
                    const rid = tp.TpReqId.fromOptionalPtr(self.req_opt);
                    try tp.leader.prefill(.{
                        .rid = rid,
                        .rows = @intCast(self.host.len),
                        .flags = self.flags,
                        .reserve_tokens = reserve_u32,
                    }, self.host);
                }

                pub fn reserve(self: @This(), goal: usize) !void {
                    try self.m.reserveFor(goal);
                }

                pub fn markLost(_: @This(), err: anyerror) void {
                    tp.markLostWith(err, "cooler_prefill_post_lead");
                }

                pub fn run(self: @This()) !mlx.mlx_array {
                    if (self.xfm.expert_stream) |engine| engine.beginForward();
                    self.want_prime.* = if (comptime @hasDecl(Spec, "beforeRunPrime"))
                        Spec.beforeRunPrime(self.xfm, self.m, self.host.len, self.prefill_rest, self.spliced)
                    else
                        0;
                    defer if (self.xfm.expert_stream) |engine| engine.finishForward(self.host.len);
                    return plan_mod.run(self.m, self.host, self.vision, if (self.skip_lm_head) .hidden_last else .last);
                }
            };

            const logits = try runPrefillWithParallelReserve(RunHooks, .{
                .xfm = xfm,
                .m = m,
                .req_opt = req_opt,
                .host = host,
                .vision = vision,
                .spliced = spliced,
                .flags = flags,
                .prefill_rest = ctx.prefill_rest,
                .skip_lm_head = ctx.skip_lm_head,
                .want_prime = &want_prime,
            }, reserve_goal);
            ctx.cache.step = r.pos;
            if (spliced) ctx.vision_splice_offset += std.mem.count(u32, host, &.{Spec.imageTokenId(m)});
            if (comptime @hasDecl(Spec, "afterRunPrime")) {
                if (want_prime > 0) {
                    errdefer _ = mlx.mlx_array_free(logits);
                    try Spec.afterRunPrime(xfm, m, r, host, want_prime);
                }
            }
            if (ctx.skip_lm_head or logits.ctx == null) return logits;
            defer _ = mlx.mlx_array_free(logits);
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, 1, mlx.getShape(logits)[1] }, 3, xfm.s));
            return out;
        }
    };
}

/// Shared `*_plan.zig` mechanical arena dispatch, joined-tick guards, arena mounting,
/// warm-spec deduplication, and expert-rate hashing.
pub fn PlanExec(comptime Spec: type) type {
    const ModelT = Spec.Model;
    const RequestT = Spec.Request;
    const PlansT = Spec.Plans;
    const ReadoutT = Spec.Readout;
    const SegT = Spec.Seg;
    const GroupT = Spec.Group;
    const DrafterT = Spec.Drafter;
    const DraftT = Spec.Draft;
    const log_tag = Spec.log_tag;

    return struct {
        pub fn isNarrowForward(m: *const ModelT, p: *const PlansT, ids: []const u32, vision: ?ModelT.VisionRows, req_: *const RequestT) bool {
            const has_verify = if (comptime @hasField(PlansT, "verify_on")) p.verify_on else p.drafter != null;
            const verify_max: usize = if (has_verify) @intCast(Spec.verify_rows_max) else 1;
            return plan_host.dispatch.narrowForwardFits(.{
                .rows = ids.len,
                .max_narrow = verify_max,
                .kv_matches = std.meta.eql(req_.kv, p.kv),
                .has_vision = m.splicesImage(ids, vision),
            });
        }

        pub fn run(m: *ModelT, ids: []const u32, vision: ?ModelT.VisionRows, readout: ReadoutT) !mlx.mlx_array {
            const p = m.plans orelse return m.forwardServed(ids, vision, readout);
            const req_ = m.reqConst();
            if (m.bound) |r| if (!m.isParkedSeat(r) and m.logits_fixed[0] != null) try m.makeRequestLogits(r);
            const kind: plan_host.dispatch.ExecKind = if (isNarrowForward(m, p, ids, vision, req_)) .narrow else .wide;
            const at = req_.pos;
            var guard = try plan_host.dispatch.enterArena(&p.host, kind, 0);
            defer guard.deinit();
            const logits = blk: {
                const scope: ?GemmScope = if (kind == .wide) try GemmScope.begin() else null;
                defer if (scope) |sc| sc.end();
                break :blk m.forwardServed(ids, vision, readout);
            } catch |e| {
                guard.deinit();
                if (plan_host.dispatch.logArenaRefusal(log_tag, ids.len, at, p.region_rows)) return error.WideFull;
                return e;
            };
            errdefer _ = mlx.mlx_array_free(logits);
            try guard.finish();
            return logits;
        }

        pub fn runDraftBatchSerial(
            m: *ModelT,
            d: *const DrafterT,
            reqs: []const *RequestT,
            t1s: []const u32,
            n_use: usize,
            comptime runDraftLimitFn: fn (*ModelT, *const DrafterT, u32, ?usize) anyerror!DraftT,
            out_drafts: []DraftT,
        ) !void {
            var made: usize = 0;
            errdefer for (out_drafts[0..made]) |*b| b.deinit();
            for (reqs, t1s, out_drafts) |r, t1, *dst| {
                const lent = m.lend(r);
                defer lent.end();
                dst.* = try runDraftLimitFn(m, d, t1, n_use);
                made += 1;
            }
        }

        pub fn beginJoined(m: *ModelT, segs: []const SegT) !ArenaHost.NarrowGuard {
            const p = m.plans orelse return Spec.ModelMissingErr;
            for (segs) |sg| if (!std.meta.eql(sg.request.kv, p.kv)) {
                log.err(log_tag ++ " a joined tick's request holds a kv the load's plans do not: refused, never served in the wide region\n", .{});
                return Spec.JoinedKvUnplannedErr;
            };
            const cap_by_slots = if (@hasDecl(Spec, "cap_joined_by_slots")) Spec.cap_joined_by_slots else true;
            const max_plain = if (cap_by_slots) @min(p.joined, Spec.max_joined_slots) else p.joined;
            if (segs.len > max_plain) {
                log.err(log_tag ++ " a joined tick of {d} rows: the load plans plain joined ticks up to {d}\n", .{ segs.len, max_plain });
                return Spec.RowsWidthErr;
            }
            if (comptime @hasDecl(Spec, "reserve_joined_requests") and Spec.reserve_joined_requests) {
                for (segs) |sg| if (sg.request.needsReserve(sg.request.pos + 1)) {
                    const lent = m.lend(sg.request);
                    defer lent.end();
                    try m.reserveFor(if (comptime @hasDecl(Spec, "reserveJoinedGoal"))
                        Spec.reserveJoinedGoal(m, sg.request, 1)
                    else
                        @max(sg.request.reach, sg.request.pos + 1));
                };
            }
            if (m.logits_fixed[0] != null) for (segs) |sg| try m.makeRequestLogits(sg.request);
            return p.host.beginNarrow();
        }

        pub fn endJoined(guard: *ArenaHost.NarrowGuard, segs: []const SegT) !void {
            guard.finish() catch |e| {
                for (segs) |sg| sg.request.reset();
                return e;
            };
        }

        pub fn beginJoinedGroups(m: *ModelT, groups: []const GroupT) !ArenaHost.NarrowGuard {
            const p = m.plans orelse return Spec.ModelMissingErr;
            var total_rows: usize = 0;
            for (groups) |g| {
                if (!std.meta.eql(g.request.kv, p.kv)) {
                    log.err(log_tag ++ " a joined group tick's request holds a kv the load's plans do not: refused, never served in the wide region\n", .{});
                    return Spec.JoinedKvUnplannedErr;
                }
                total_rows += g.ids.len;
            }
            const cap_by_slots = if (@hasDecl(Spec, "cap_joined_by_slots")) Spec.cap_joined_by_slots else true;
            if ((cap_by_slots and groups.len > Spec.max_joined_slots) or total_rows > p.joined) {
                log.err(log_tag ++ " a joined group tick of {d} slots / {d} rows: the load plans up to {d} slots / {d} rows\n", .{ groups.len, total_rows, Spec.max_joined_slots, p.joined });
                return Spec.RowsWidthErr;
            }
            if (comptime @hasDecl(Spec, "reserve_joined_requests") and Spec.reserve_joined_requests) {
                for (groups) |g| if (g.request.needsReserve(g.request.pos + g.ids.len)) {
                    const lent = m.lend(g.request);
                    defer lent.end();
                    try m.reserveFor(if (comptime @hasDecl(Spec, "reserveJoinedGoal"))
                        Spec.reserveJoinedGoal(m, g.request, g.ids.len)
                    else
                        @max(g.request.reach, g.request.pos + g.ids.len));
                };
            }
            if (m.logits_fixed[0] != null) for (groups) |g| try m.makeRequestLogits(g.request);
            return p.host.beginNarrow();
        }

        pub fn endJoinedGroups(guard: *ArenaHost.NarrowGuard, groups: []const GroupT) !void {
            guard.finish() catch |e| {
                for (groups) |g| g.request.reset();
                return e;
            };
        }

        pub fn makeArena(
            m: *ModelT,
            p: *PlansT,
            wide_rows: usize,
            comptime regionAtFn: fn (*ModelT, *PlansT, usize) anyerror!plan.region.Need,
        ) !void {
            const wide_need: plan.region.Need = if (wide_rows > 0) try regionAtFn(m, p, wide_rows) else .{};
            p.region = wide_need;
            p.region_rows = wide_rows;
            try p.host.mount(p.narrow, wide_need.max(p.encode), p.alignment, p.guard, null, .within_wide);
            const layout = p.layoutWith(wide_need);
            plan_host.arena_host.logArenaReady(log_tag, layout, p.host.narrowBytes(), wide_rows);
        }

        pub fn appendUniqueWarmSpec(
            comptime WarmSpecT: type,
            list: *std.ArrayList(WarmSpecT),
            gpa: std.mem.Allocator,
            reach: usize,
            spec: WarmSpecT,
        ) !void {
            if (spec.rows == 0 or spec.rows > reach or spec.n + spec.rows > reach) return;
            const max_all: usize = if (comptime @hasDecl(Spec, "burst_verify_rows_max"))
                @intCast(Spec.burst_verify_rows_max)
            else
                @intCast(Spec.verify_rows_max);
            if (spec.readout == .all and spec.rows > max_all) return;
            for (list.items) |existing| if (std.meta.eql(existing, spec)) return;
            try list.append(gpa, spec);
        }

        pub fn expertRatesHash(m: *const ModelT) [16]u8 {
            var d: manifest.Digest = .{};
            const n_layers = Spec.layerCount(m);
            if (m.experts) |eng| {
                d.addInt("trellis n", eng.geometry.trellis_n);
                const mask = eng.geometry.trellis_rates orelse 0;
                d.addInt("trellis rates lo", @truncate(mask));
                d.addInt("trellis rates hi", @truncate(mask >> 64));
                for (0..n_layers) |l| {
                    if (!Spec.isMoeLayer(m, l)) continue;
                    const pools = eng.layerPools(@intCast(l));
                    d.addInt("groups", pools.groupCount());
                    for (0..pools.groupCount()) |g| {
                        d.addInt("slots", pools.slotsOf(g));
                        d.addInt("kept", pools.keptOf(g));
                    }
                }
            } else {
                for (0..n_layers) |l| {
                    if (Spec.residentRateBank(m, l)) |rb| {
                        d.addInt("rb groups", rb.count);
                        for (0..rb.count) |g| {
                            d.addInt("rg0", rb.rates[g][0]);
                            d.addInt("rg1", rb.rates[g][1]);
                            d.addInt("rg2", rb.rates[g][2]);
                        }
                    }
                }
            }
            return d.hex();
        }

        pub fn recordPasses(
            comptime ProbeT: type,
            m: *ModelT,
            gpa: std.mem.Allocator,
            probe: ProbeT,
            reach: usize,
            fill: core.Fill,
            ids: plan.probe.Ids,
            comptime recordPassFn: fn (*ModelT, std.mem.Allocator, ProbeT, usize, core.Fill, plan.probe.Ids, *plan.Driver) anyerror!plan_trace.Trace,
        ) !plan.probe.Passes {
            const Ctx = struct { m: *ModelT, probe: ProbeT, reach: usize, fill: core.Fill, ids: plan.probe.Ids };
            const runOne = struct {
                fn f(c: Ctx, alloc: std.mem.Allocator, driver: *plan.Driver) !plan_trace.Trace {
                    return recordPassFn(c.m, alloc, c.probe, c.reach, c.fill, c.ids, driver);
                }
            }.f;
            return plan.probe.recordPasses(gpa, Ctx{ .m = m, .probe = probe, .reach = reach, .fill = fill, .ids = ids }, runOne);
        }

        pub fn recordChecked(
            comptime ProbeT: type,
            m: *ModelT,
            gpa: std.mem.Allocator,
            probe: ProbeT,
            reach: usize,
            comptime recordPassFn: fn (*ModelT, std.mem.Allocator, ProbeT, usize, core.Fill, plan.probe.Ids, *plan.Driver) anyerror!plan_trace.Trace,
        ) !plan.probe.Passes {
            const Seed = struct { fill: core.Fill, ids: plan.probe.Ids };
            const Ctx = struct { m: *ModelT, probe: ProbeT, reach: usize };
            const runOne = struct {
                fn f(c: Ctx, alloc: std.mem.Allocator, seed: Seed, driver: *plan.Driver) !plan_trace.Trace {
                    return recordPassFn(c.m, alloc, c.probe, c.reach, seed.fill, seed.ids, driver);
                }
            }.f;
            var mm: plan.probe.Mismatch = undefined;
            return plan.probe.recordChecked(
                gpa,
                Seed{ .fill = .zeros, .ids = .zeros },
                Seed{ .fill = .ramp, .ids = .spread },
                &mm,
                Ctx{ .m = m, .probe = probe, .reach = reach },
                runOne,
            ) catch |e| switch (e) {
                error.ProbeDataSteers => {
                    plan.probe.logDataSteers(log_tag, probe.rows, probe.n, mm);
                    return Spec.PlanDataSteersErr;
                },
                else => return e,
            };
        }

        pub fn recordForwardPass(
            comptime ProbeT: type,
            m: *ModelT,
            gpa: std.mem.Allocator,
            probe: ProbeT,
            reach: usize,
            fill: core.Fill,
            ids_kind: plan.probe.Ids,
            driver: *plan.Driver,
        ) !plan_trace.Trace {
            const own = m.lendOwn();
            defer own.end();
            const keep_was = m.keep_hidden;
            defer m.keep_hidden = keep_was;
            m.keep_hidden = probe.keep_hidden;
            const kv_was = m.own.kv;
            defer m.own.kv = kv_was;
            m.own.kv = probe.kv;
            const held = m.logits_fixed;
            const turn = m.logits_turn;
            m.logits_fixed = .{ null, null };
            defer {
                m.freeLogitsBlocks();
                m.logits_fixed = held;
                m.logits_turn = turn;
            }
            m.reset();
            defer m.reset();
            var img_rows_arr: ?mlx.mlx_array = null;
            defer if (img_rows_arr) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const splice_count: usize = if (Spec.canSpliceVision(m) and probe.image_rows > 0) @min(@as(usize, probe.image_rows), probe.rows) else 0;
            {
                var rec = plan.Recorder.begin(gpa);
                defer rec.deinit();
                var state_driver: plan.Driver = .{ .gpa = gpa };
                defer state_driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
                defer core.endRecording() catch {};
                try m.dryState(probe.n, reach);
                if (held[0] != null) try m.makeLogitsBlocks();
                if (splice_count > 0) {
                    var z = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(z);
                    const sh = [_]c_int{ 1, @intCast(splice_count + 1), @intCast(Spec.hiddenDim(m)) };
                    try mlx.check(mlx.mlx_zeros(&z, &sh, 3, Spec.vision_image_dtype, m.s));
                    img_rows_arr = z;
                }
            }
            const ids = try gpa.alloc(u32, probe.rows);
            defer gpa.free(ids);
            Spec.spreadIds(&m.config, ids, ids_kind);
            if (splice_count > 0) {
                @memset(ids[0..splice_count], Spec.imageTokenId(m));
            }
            const vision: ?ModelT.VisionRows = if (img_rows_arr) |a| .{ .rows = a, .offset = 1 } else null;
            const wide_ok = probe.phase == .wide or probe.rows > @as(usize, @intCast(Spec.verify_rows_max)) or splice_count > 0;
            var rec = plan.Recorder.begin(gpa);
            defer rec.deinit();
            {
                try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
                defer core.endRecording() catch {};
                const scope = if (wide_ok) try GemmScope.begin() else null;
                defer if (scope) |sc| sc.end();
                const lg = try m.forwardServed(ids, vision, probe.readout);
                if (probe.readout != .none) _ = mlx.mlx_array_free(lg);
            }
            return rec.end() catch |e| {
                if (e == error.PlanEscape) {
                    const at = rec.escape.?;
                    log.err(log_tag ++ " an ask of {d} B outlives a forward of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.n, at });
                }
                return e;
            };
        }

        pub fn recordJoinedPass(
            comptime ProbeT: type,
            m: *ModelT,
            gpa: std.mem.Allocator,
            probe: ProbeT,
            n: usize,
            reach: usize,
            fill: core.Fill,
            ids_kind: plan.probe.Ids,
            driver: *plan.Driver,
        ) !plan_trace.Trace {
            const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
            if (n == 0 or n > max_rows) return Spec.RowsWidthErr;
            const own = m.lendOwn();
            defer own.end();
            const keep_was = m.keep_hidden;
            defer m.keep_hidden = keep_was;
            m.keep_hidden = probe.keep_hidden;
            const reqs = try gpa.alloc(RequestT, n);
            defer gpa.free(reqs);
            var made: usize = 0;
            defer for (reqs[0..made]) |*r| r.deinit();
            var segs: [max_rows]SegT = undefined;
            var ids: [max_rows]u32 = undefined;
            m.reset();
            defer m.reset();
            {
                var rec = plan.Recorder.begin(gpa);
                defer rec.deinit();
                var state_driver: plan.Driver = .{ .gpa = gpa };
                defer state_driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
                defer core.endRecording() catch {};
                for (0..n) |i| {
                    reqs[i] = try Spec.initDryRequest(gpa, m, probe.kv);
                    made = i + 1;
                    const lent = m.lend(&reqs[i]);
                    defer lent.end();
                    const ni = if (probe.ns.len > 0) probe.ns[i] else probe.n;
                    try m.dryState(ni, reach);
                }
            }
            var rec = plan.Recorder.begin(gpa);
            defer rec.deinit();
            {
                try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
                defer core.endRecording() catch {};
                const push = m.pushRowsLmHeadNax(if (probe.lm_head_nax) true else null);
                defer push.end();
                const scope = try GemmScope.begin();
                defer scope.end();
                Spec.spreadIds(&m.config, ids[0..n], ids_kind);
                for (0..n) |i| segs[i] = .{ .request = &reqs[i], .id = ids[i] };
                const joined = try Spec.extendRows(m, segs[0..n]);
                _ = mlx.mlx_array_free(joined);
            }
            return rec.end() catch |e| {
                if (e == error.PlanEscape) {
                    const at = rec.escape.?;
                    log.err(log_tag ++ " an ask of {d} B outlives a joined tick of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, n, probe.n, at });
                }
                return e;
            };
        }

        pub fn recordJoinedGroupsPass(
            comptime ProbeT: type,
            m: *ModelT,
            gpa: std.mem.Allocator,
            probe: ProbeT,
            reach: usize,
            fill: core.Fill,
            ids_kind: plan.probe.Ids,
            driver: *plan.Driver,
        ) !plan_trace.Trace {
            const max_slots: usize = Spec.max_joined_slots;
            const max_w_slot: usize = @intCast(Spec.verify_rows_max);
            const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
            const n = probe.groups.len;
            if (n == 0 or n > max_slots) return Spec.RowsWidthErr;
            var total_w: usize = 0;
            var any_multi = false;
            for (probe.groups) |w| {
                if (w == 0 or w > max_w_slot) return Spec.RowsWidthErr;
                if (w > 1) any_multi = true;
                total_w += w;
            }
            if (total_w > max_rows) return Spec.RowsWidthErr;
            const own = m.lendOwn();
            defer own.end();
            const keep_was = m.keep_hidden;
            defer m.keep_hidden = keep_was;
            m.keep_hidden = if (comptime @hasDecl(Spec, "force_keep_hidden_on_multi_group") and Spec.force_keep_hidden_on_multi_group)
                (probe.keep_hidden or any_multi)
            else
                probe.keep_hidden;
            const held = m.logits_fixed;
            const turn = m.logits_turn;
            m.logits_fixed = .{ null, null };
            defer {
                m.freeLogitsBlocks();
                m.logits_fixed = held;
                m.logits_turn = turn;
            }
            const reqs = try gpa.alloc(RequestT, n);
            defer gpa.free(reqs);
            var made: usize = 0;
            defer for (reqs[0..made]) |*r| r.deinit();
            var ids: [max_slots][max_w_slot]u32 = undefined;
            var groups: [max_slots]GroupT = undefined;
            m.reset();
            defer m.reset();
            {
                var rec = plan.Recorder.begin(gpa);
                defer rec.deinit();
                var state_driver: plan.Driver = .{ .gpa = gpa };
                defer state_driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &state_driver } }, &rec);
                defer core.endRecording() catch {};
                for (0..n) |i| {
                    reqs[i] = try Spec.initDryRequest(gpa, m, probe.kv);
                    made = i + 1;
                    const lent = m.lend(&reqs[i]);
                    defer lent.end();
                    const ni = if (probe.ns.len > 0) probe.ns[i] else probe.n;
                    try m.dryState(ni, reach);
                    try m.makeRequestLogits(&reqs[i]);
                }
                if (held[0] != null) try m.makeLogitsBlocks();
            }
            var rec = plan.Recorder.begin(gpa);
            defer rec.deinit();
            {
                try core.beginRecording(.{ .dry = .{ .driver = driver, .fill = fill } }, &rec);
                defer core.endRecording() catch {};
                const push = m.pushRowsLmHeadNax(if (probe.lm_head_nax) true else null);
                defer push.end();
                const scope = try GemmScope.begin();
                defer scope.end();
                for (0..n) |i| {
                    const w: usize = probe.groups[i];
                    Spec.spreadIds(&m.config, ids[i][0..w], ids_kind);
                    groups[i] = .{ .request = &reqs[i], .ids = ids[i][0..w] };
                }
                const joined = try Spec.extendGroups(m, groups[0..n]);
                if (joined.ctx != null) {
                    defer _ = mlx.mlx_array_free(joined);
                    var start: usize = 0;
                    for (groups[0..n], 0..) |g, i| {
                        const w_i: usize = probe.groups[i];
                        const v = try Spec.writeGroupBlock(m, g.request, joined, @intCast(start), @intCast(start + w_i), w_i, m.s);
                        _ = mlx.mlx_array_free(v);
                        start += w_i;
                    }
                }
            }
            return rec.end() catch |e| {
                if (e == error.PlanEscape) {
                    const at = rec.escape.?;
                    log.err(log_tag ++ " an ask of {d} B outlives a joined groups tick of {d} rows at {d} (ordinal {d})\n", .{ rec.asks.items[at].bytes, probe.rows, probe.n, at });
                }
                return e;
            };
        }
    };
}

/// Shared `*_drafter.zig` mechanical glue for Cooler architectures using `drafter_round.Rounds(Hooks)`.
pub fn CoolerDrafter(comptime Spec: type) type {
    const state_mod = Spec.state_mod;
    const StateT = state_mod.State;
    const plan_mod = Spec.plan_mod;
    const head_mod = Spec.head_mod;
    const RequestT = Spec.Request;
    const DraftT = Spec.Draft;
    const VerifyT = Spec.Verify;
    const max_rows: usize = Spec.max_rows;

    return struct {
        pub const kinds = head_mod.kinds;
        pub const head_kind = head_mod.head_kind;
        pub const Head = head_mod.Head;
        pub const headOf = head_mod.headOf;

        pub fn groupEligible(gen: *const Generator) bool {
            if (!gen.drafter_on or gen.done or gen.spec_disabled_runtime) return false;
            if (gen.sampling.constraint != null or sampler.penaltyActive(gen.sampling)) return false;
            if (gen.sampling.think_bound != null or gen.sampling.call_force != null) return false;
            return !gen.samplesSync();
        }

        pub fn draftBlock(xfm: *Trunk, ctx: *ForwardCtx, t1: u32) !Hooks.Draft {
            return Hooks.draft(xfm, ctx, t1);
        }

        pub fn draftBatch(
            xfm: *Trunk,
            ctxs: []const *ForwardCtx,
            t1s: []const u32,
            max_drafts: usize,
            out: []Hooks.Draft,
        ) !void {
            const st = xfm.arch_state.getMut(StateT) orelse return Spec.ModelMissingErr;
            const m = st.model orelse return Spec.ModelMissingErr;
            const d = &(st.drafter orelse return Spec.DrafterMissingErr);
            const n = ctxs.len;
            if (n == 0 or n > Spec.max_batch_slots or t1s.len != n or out.len != n) return Spec.RowsWidthErr;
            const cap = if (comptime @hasDecl(Spec, "clampBatchDrafts")) Spec.clampBatchDrafts(d, max_drafts) else max_drafts;
            var reqs: [Spec.max_batch_slots]*RequestT = undefined;
            for (ctxs, 0..) |ctx, i| {
                const req = state_mod.requestOf(ctx) orelse return Spec.NoRequestErr;
                if (req.pos != ctx.cache.step) return Spec.CachePositionMismatchErr;
                reqs[i] = req;
            }
            return plan_mod.runDraftBatch(m, d, reqs[0..n], t1s, cap, out);
        }

        pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
            const st = xfm.arch_state.get(StateT) orelse return Spec.ModelMissingErr;
            const m = st.model orelse return Spec.ModelMissingErr;
            const scope = m.enterForward(state_mod.requestOf(ctx));
            defer scope.endForward();
            const r = m.req();
            if (r.pos != ctx.cache.step) return Spec.CachePositionMismatchErr;
            if (ids.len == 0 or ids.len > max_rows) return error.SpecDecodeUnsupported;
            if (r.verify != null) return Spec.VerifyOpenErr;
            if (comptime @hasDecl(Spec, "ensureVerifyReserve")) {
                try Spec.ensureVerifyReserve(m, r, ctx, ids.len);
            }
            var v: VerifyT = .{
                .mark = if (ids.len > 1) try m.markSpan(ids.len) else null,
                .ids = @splat(0),
                .n = ids.len,
            };
            @memcpy(v.ids[0..ids.len], ids);
            if (tp.isLost()) return error.TpLost;
            r.verify = v;
            errdefer state_mod.dropVerifyReq(m, r, false);
            if (tpCanLead()) {
                const req_opt = state_mod.requestOf(ctx);
                markTpLed(req_opt);
                const rid = tp.TpReqId.fromOptionalPtr(req_opt);
                var guard = try tp.leader.beginGroupVerify(rid, @intCast(ids.len), ids);
                guard.disown();
            }
        }

        pub fn finishGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
            return Hooks.finish(xfm, ctx, accepted);
        }

        pub const Hooks = struct {
            pub const Draft = DraftT;
            pub const row_grammar = @import("../text_chat.zig").row_grammar;
            pub const max_verify_rows: u8 = max_rows;
            pub const diag_env = Spec.diag_env;
            pub const copy_narrow: usize = Spec.copy_narrow;
            pub const gate_non_exact: bool = if (@hasDecl(Spec, "gate_non_exact")) Spec.gate_non_exact else false;

            pub fn draft(xfm: *Trunk, ctx: *ForwardCtx, t1: u32) !Draft {
                return draftMeasured(xfm, ctx, t1, null, null);
            }

            pub fn draftMeasured(
                xfm: *Trunk,
                ctx: *ForwardCtx,
                t1: u32,
                limit: ?u32,
                meter: ?*round_meter.RoundMeter,
            ) !Draft {
                _ = meter;
                const st = xfm.arch_state.getMut(StateT) orelse return Spec.ModelMissingErr;
                const m = st.model orelse return Spec.ModelMissingErr;
                const d = &(st.drafter orelse return Spec.DrafterMissingErr);
                const scope = m.enterForward(state_mod.requestOf(ctx));
                defer scope.endForward();
                if (m.reqConst().pos != ctx.cache.step) return Spec.CachePositionMismatchErr;
                const lim: ?usize = if (comptime @hasDecl(Spec, "resolveDraftLimit"))
                    Spec.resolveDraftLimit(d, limit)
                else if (limit) |l|
                    @as(usize, l)
                else
                    null;
                return plan_mod.runDraftLimit(m, d, t1, lim);
            }

            pub fn verify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !mlx.mlx_array {
                const st = xfm.arch_state.get(StateT) orelse return Spec.ModelMissingErr;
                const m = st.model orelse return Spec.ModelMissingErr;
                const scope = m.enterForward(state_mod.requestOf(ctx));
                defer scope.endForward();
                const r = m.req();
                if (r.pos != ctx.cache.step) return Spec.CachePositionMismatchErr;
                const verify_limit: usize = if (comptime @hasDecl(Spec, "verifyRowsCap")) Spec.verifyRowsCap(m) else max_rows;
                const ids_cap: usize = @typeInfo(@FieldType(VerifyT, "ids")).array.len;
                if (ids.len == 0 or ids.len > verify_limit or ids.len > ids_cap) return error.SpecDecodeUnsupported;
                if (r.verify != null) return Spec.VerifyOpenErr;
                if (comptime @hasDecl(Spec, "ensureVerifyReserve")) {
                    try Spec.ensureVerifyReserve(m, r, ctx, ids.len);
                }
                var v: VerifyT = .{
                    .mark = if (ids.len > 1) try m.markSpan(ids.len) else null,
                    .ids = @splat(0),
                    .n = ids.len,
                };
                @memcpy(v.ids[0..ids.len], ids);
                // Install `r.verify` before running forward so model hooks observe the open verify;
                // on any failure, `dropVerifyReq` drops the mark and clears `r.verify`.
                if (tp.isLost()) return error.TpLost;
                r.verify = v;
                errdefer state_mod.dropVerifyReq(m, r, false);
                if (tpCanLead()) {
                    const req_opt = state_mod.requestOf(ctx);
                    markTpLed(req_opt);
                    const rid = tp.TpReqId.fromOptionalPtr(req_opt);
                    try tp.leader.verify(rid, ids, 0);
                }
                if (xfm.expert_stream) |engine| engine.beginForward();
                defer if (xfm.expert_stream) |engine| engine.finishForward(ids.len);
                const logits = try plan_mod.run(m, ids, null, .all);
                defer _ = mlx.mlx_array_free(logits);
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, @intCast(ids.len), mlx.getShape(logits)[1] }, 3, xfm.s));
                ctx.cache.step = r.pos;
                return out;
            }

            pub fn verifyPlain(xfm: *Trunk, ctx: *ForwardCtx, id: u32) !mlx.mlx_array {
                const st = xfm.arch_state.get(StateT) orelse return Spec.ModelMissingErr;
                const m = st.model orelse return Spec.ModelMissingErr;
                const scope = m.enterForward(state_mod.requestOf(ctx));
                defer scope.endForward();
                const r = m.req();
                if (r.pos != ctx.cache.step) return Spec.CachePositionMismatchErr;
                if (r.verify != null) return Spec.VerifyOpenErr;
                if (comptime @hasDecl(Spec, "ensureVerifyReserve")) {
                    try Spec.ensureVerifyReserve(m, r, ctx, 1);
                }
                var v: VerifyT = .{ .mark = null, .ids = @splat(0), .n = 1 };
                v.ids[0] = id;
                const was_keep = m.keep_hidden;
                m.keep_hidden = false;
                defer m.keep_hidden = was_keep;
                m.dropHidden();
                if (comptime @hasDecl(Spec, "onPlainDropHidden")) Spec.onPlainDropHidden(r);
                if (tp.isLost()) return error.TpLost;
                if (tpCanLead()) {
                    const req_opt = state_mod.requestOf(ctx);
                    markTpLed(req_opt);
                    const rid = tp.TpReqId.fromOptionalPtr(req_opt);
                    try tp.leader.verify(rid, &.{id}, 0);
                }
                if (xfm.expert_stream) |engine| engine.beginForward();
                defer if (xfm.expert_stream) |engine| engine.finishForward(1);
                const logits = try plan_mod.run(m, &.{id}, null, .last);
                defer _ = mlx.mlx_array_free(logits);
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ 1, 1, mlx.getShape(logits)[1] }, 3, xfm.s));
                r.verify = v;
                ctx.cache.step = r.pos;
                return out;
            }

            pub fn setPlainKeepHidden(xfm: *Trunk, keep: bool) bool {
                const st = xfm.arch_state.get(StateT) orelse return false;
                const m = st.model orelse return false;
                const was = m.keep_hidden;
                m.keep_hidden = keep;
                if (!keep and (!m.serves_requests or m.bound != null)) {
                    m.dropHidden();
                    if (comptime @hasDecl(Spec, "onPlainDropHidden")) Spec.onPlainDropHidden(m.req());
                }
                return was;
            }

            pub fn hasHandover(xfm: *Trunk, ctx: *ForwardCtx) bool {
                const st = xfm.arch_state.get(StateT) orelse return false;
                const m = st.model orelse return false;
                const r = state_mod.requestOf(ctx) orelse &m.own;
                return m.hasHandover(r);
            }

            pub fn abort(xfm: *Trunk, ctx: *ForwardCtx) void {
                const st = xfm.arch_state.get(StateT) orelse return;
                const m = st.model orelse return;
                const scope = m.enterForward(state_mod.requestOf(ctx));
                defer scope.endForward();
                if (tpCanLead()) {
                    tp.leader.dropGroup(tp.TpReqId.fromOptionalPtr(state_mod.requestOf(ctx))) catch {};
                }
                state_mod.dropVerifyReq(m, m.req(), false);
                m.reset();
                ctx.cache.step = 0;
            }

            pub fn finish(xfm: *Trunk, ctx: *ForwardCtx, accepted: usize) !void {
                const st = xfm.arch_state.getMut(StateT) orelse return Spec.ModelMissingErr;
                const m = st.model orelse return Spec.ModelMissingErr;
                const scope = m.enterForward(state_mod.requestOf(ctx));
                defer scope.endForward();
                const r = m.req();
                const v = if (r.verify) |*vp| vp else return Spec.VerifyNotOpenErr;
                const keep = 1 + accepted;
                if (keep > v.n) return error.SpecDecodeUnsupported;
                if (tp.isLost()) return error.TpLost;
                if (tpCanLead()) {
                    const req_opt = state_mod.requestOf(ctx);
                    markTpLed(req_opt);
                    const rid = tp.TpReqId.fromOptionalPtr(req_opt);
                    try tp.leader.end(rid, @intCast(accepted));
                }
                if (keep < v.n) {
                    if (comptime @hasDecl(Spec, "tryFastKeepRows")) {
                        if (Spec.tryFastKeepRows(m, &v.mark.?, keep)) {
                            try m.keepRows(&v.mark.?, keep);
                        } else {
                            if (xfm.expert_stream) |engine| engine.beginForward();
                            defer if (xfm.expert_stream) |engine| engine.finishForward(keep);
                            try m.rollbackTo(&v.mark.?, v.ids[0..keep]);
                        }
                    } else {
                        if (xfm.expert_stream) |engine| engine.beginForward();
                        defer if (xfm.expert_stream) |engine| engine.finishForward(keep);
                        try m.rollbackTo(&v.mark.?, v.ids[0..keep]);
                    }
                }
                var done = r.verify.?;
                r.verify = null;
                if (done.mark) |*mk| m.dropMark(mk);
                ctx.cache.step = r.pos;
                if (comptime @hasDecl(Spec, "afterFinishVerify")) {
                    try Spec.afterFinishVerify(st, m, r, done.ids[0..keep]);
                }
            }

            pub fn widthExact(xfm: *Trunk) bool {
                return Spec.widthExact(xfm);
            }

            pub fn verdictStream(_: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
                return s;
            }

            pub fn sampledDraws(sampling: sampler.SamplingParams, logits: mlx.mlx_array, rows: usize, s: mlx.mlx_stream) !mlx.mlx_array {
                const host = mlx.engine.enter(s);
                defer host.end();
                const verdict_limit: usize = if (comptime @hasDecl(Spec, "burst_max_rows"))
                    @max(Spec.max_verdict_rows, Spec.burst_max_rows)
                else
                    Spec.max_verdict_rows;
                if (rows == 0 or rows > verdict_limit or !host.own) return error.SpecDecodeUnsupported;
                var masked = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(masked);
                if (sampling.suppress_mask) |mk| try sampler.applySuppressMask(&masked, logits, mk, s);
                const rows2d = try spec_types.verifyRows2d(if (sampling.suppress_mask != null) masked else logits, @intCast(rows - 1), s);
                defer _ = mlx.mlx_array_free(rows2d);
                return sampler.engineDraws(rows2d, sampling, s);
            }

            pub fn vocab(xfm: *Trunk) usize {
                return Spec.vocab(xfm);
            }

            pub fn stageBlock(xfm: *const Trunk) u32 {
                return head_mod.stageBlock(xfm);
            }

            pub fn copyArm(xfm: *Trunk) ?drafter_round.CopyArm {
                return Spec.copyArm(xfm, Hooks.widthExact(xfm));
            }

            pub const has_burst_arm: bool = @hasDecl(Spec, "burstArm");

            pub fn burstArm(xfm: *Trunk, sampling: sampler.SamplingParams) ?drafter_round.BurstArm {
                if (comptime has_burst_arm) return Spec.burstArm(xfm, sampling);
                return null;
            }

            pub fn narrowVerifyMax(xfm: *Trunk) ?usize {
                return Spec.narrowVerifyMax(xfm);
            }
        };

        pub const rounds = drafter_round.Rounds(Hooks);
        pub const nextDrafterRound = rounds.nextDrafterRound;
        pub const drafterResumeAfterForced = rounds.drafterResumeAfterForced;
    };
}

// Keep one draft beyond the uniform verify share. A longer prefix can
// displace another slot's drafts while its estimated survival stays above 40%.
fn residentDraftWidth(target_rows: usize, priors: []const f32, limits: []const usize) usize {
    if (priors.len == 0) return 0;
    const share = if (target_rows == 0) 0 else @max(@as(usize, 1), target_rows / priors.len);
    var width: usize = 0;
    for (priors, limits) |prior, limit| {
        const p: f32 = if (std.math.isFinite(prior)) std.math.clamp(prior, 0, 1) else 0;
        width = @max(width, @min(share, limit));
        if (limit <= width) continue;
        var survival: f32 = 1;
        for (1..limit + 1) |d| {
            survival *= p;
            if (survival < 0.4) break;
            width = @max(width, d);
        }
    }
    return width;
}

fn residentCurve(curve: group_sched.VerifyCurve, n: usize, cap: usize) group_sched.VerifyCurve {
    var priced = curve;
    // At five or more slots, stopping at sixteen rows starves the batch.
    if (n <= 4) priced.spill16_ms = 6;
    if (cap > 32) priced.spill32_ms = 9.57;
    return priced;
}

/// Null skips the stage. The shared gate normally restricts exploration to streamed
/// loads. Opt in for this block drafter without changing the load's observation policy.
fn predraftFloor(gs: *group_policy.GroupSchedState, n: usize, cap: usize, priors: []const f32, limits: []const usize, forced: bool, resident_curve: bool) ?f64 {
    const slope = gs.cost.row_ms;
    if (resident_curve) gs.cost.row_ms = group_sched.VerifyCurve.narrowSlope(slope);
    defer gs.cost.row_ms = slope;
    const streamed = gs.cost.stream_mode;
    gs.cost.stream_mode = true;
    defer gs.cost.stream_mode = streamed;
    if (gs.shouldSkipPredraftBatch(n, cap, priors, limits, forced)) return null;
    return gs.predraftSlotMinPrior(n, forced);
}

/// Feeds one verified grouped slot's raw confidence logits (`f32`) and accepted count into `gs.calib`.
/// Re-exported from `group_spec_policy.observeVerifyConf` (skips non-finite `NaN` / `±Inf` logits).
pub const observeVerifyConf = group_policy.observeVerifyConf;

/// When a batch sits strictly below a measured piecewise kernel cliff (`n < cliff < eff_cap`),
/// checks whether crossing into the wider regime beats staying below the cliff under the slots'
/// acceptance priors. Checks `cliff_rows` first and falls back to `cliff_rows_2` when `n >= cliff_rows`.
/// Returns `cliff / n - 1` when staying narrow wins so `draftBatch` avoids wasted draft steps.
pub fn cliffAwareDraftWidth(
    comptime max_depth: usize,
    cost: *const group_policy.GroupCost,
    n: usize,
    cap: usize,
    priors: []const f32,
    max_d: usize,
    any_forced: bool,
) usize {
    const max_rows = group_policy.max_rows;
    if (any_forced or max_d == 0 or n == 0 or n > max_rows or priors.len == 0) return max_d;
    const eff_cap = cost.effectiveRowCap(n, cap);
    const cliff: usize = if (cost.cliff_rows > 0 and n < cost.cliff_rows and eff_cap > cost.cliff_rows and
        cost.wide_samples > 0 and std.math.isFinite(cost.cliff_ms) and cost.cliff_ms > 0.0)
        cost.cliff_rows
    else if (cost.hasSecondCliff() and n < cost.cliff_rows_2 and eff_cap > cost.cliff_rows_2 and
        cost.wide2_samples > 0 and std.math.isFinite(cost.cliff2_ms) and cost.cliff2_ms > 0.0)
        cost.cliff_rows_2
    else
        return max_d;
    const narrow_d = cliff / n -| 1;
    if (narrow_d == 0 or max_d <= narrow_d) return max_d;
    var synth_probs: [max_rows][max_depth]f32 = undefined;
    var synth_slices: [max_rows][]const f32 = undefined;
    const synth_min: [max_rows]usize = @splat(1);
    var synth_max: [max_rows]usize = undefined;
    var synth_out: [max_rows]usize = undefined;
    const d_clamped = @min(max_d, max_depth);
    for (0..n) |i| {
        if (i < priors.len) {
            const p = if (std.math.isFinite(priors[i])) std.math.clamp(priors[i], 0.05, 0.98) else 0.75;
            @memset(synth_probs[i][0..d_clamped], p);
            synth_slices[i] = synth_probs[i][0..d_clamped];
            synth_max[i] = 1 + d_clamped;
        } else {
            synth_slices[i] = &.{};
            synth_max[i] = 1;
        }
    }
    group_policy.allocateGroupWidthsPiecewise(cost, n, eff_cap, synth_min[0..n], synth_max[0..n], synth_slices[0..n], synth_out[0..n]);
    var max_w: usize = 1;
    for (synth_out[0..n]) |w| max_w = @max(max_w, w);
    return if (max_w -| 1 > narrow_d) max_d else narrow_d;
}

/// Reusable draft scope for piecewise-cliff variable-width MTP + prompt-copy grouped drafters.
pub fn PiecewiseDraftScope(comptime DraftT: type, comptime max_batch: usize, comptime max_draft_rows: usize) type {
    const max_rows = group_policy.max_rows;
    return struct {
        blocks: [max_batch]DraftT = undefined,
        n_mtp_blocks: usize = 0,
        ids_buf: [max_batch][max_draft_rows]u32 = undefined,
        ids_len: [max_batch]usize = @splat(0),
        mtp_drafts: [max_batch]usize = @splat(0),
        block_idx: [max_batch]?usize = @splat(null),
        is_copy: [max_batch]bool = @splat(false),
        strong: [max_batch]bool = @splat(false),
        slot_draft_idx: [max_batch]?usize = @splat(null),
        predraft_gated_slots: [max_rows]bool = @splat(false),
        greedy_batch_ok: bool = false,
        greedy_suppress: ?mlx.mlx_array = null,
        n_drafting: usize = 0,
        draft_ns: u64 = 0,

        pub fn reset(self: *@This()) void {
            self.n_mtp_blocks = 0;
            @memset(&self.ids_len, 0);
            @memset(&self.mtp_drafts, 0);
            @memset(&self.block_idx, null);
            @memset(&self.is_copy, false);
            @memset(&self.strong, false);
            @memset(&self.slot_draft_idx, null);
            @memset(&self.predraft_gated_slots, false);
            self.greedy_batch_ok = false;
            self.greedy_suppress = null;
            self.n_drafting = 0;
            self.draft_ns = 0;
        }

        pub fn deinit(self: *@This()) void {
            for (self.blocks[0..self.n_mtp_blocks]) |*b| b.deinit();
            self.n_mtp_blocks = 0;
            self.n_drafting = 0;
        }
        pub fn isCopy(self: *const @This(), d: usize) bool {
            return self.is_copy[d];
        }
        pub fn allCopy(self: *const @This()) bool {
            return self.n_drafting > 0 and self.n_mtp_blocks == 0;
        }
        pub fn predraftGated(self: *const @This(), slot_idx: usize) bool {
            return slot_idx < max_rows and self.predraft_gated_slots[slot_idx];
        }
        pub fn idsFor(self: *const @This(), d: usize) []const u32 {
            return self.ids_buf[d][0..self.ids_len[d]];
        }
        pub fn confFor(self: *const @This(), d: usize) []const f32 {
            const bi = self.block_idx[d] orelse return &.{};
            const full = self.blocks[bi].conf;
            return full[0..@min(self.mtp_drafts[d], full.len)];
        }
    };
}

/// Shared `*_sched.zig` mechanical glue for Cooler architectures with seated or custom prefix records,
/// joined plain decode, and grouped speculative verify via `group_sched.Runtime`.
pub fn CoolerSched(comptime Spec: type) type {
    const arch_tag = Spec.arch_tag;
    const ModelT = Spec.Model;
    const RequestT = Spec.Request;
    const has_seated = @hasDecl(Spec, "prefix_mod");
    const has_plan = @hasDecl(Spec, "plan_mod");
    const use_piecewise = @hasDecl(Spec, "piecewise_widths") and Spec.piecewise_widths;
    const state_mod = Spec.state_mod;
    const StateT = state_mod.State;
    const drafter_mod = Spec.drafter_mod;
    const free_narrow_widths = @hasDecl(drafter_mod, "free_narrow_widths") and drafter_mod.free_narrow_widths;
    const skip_prior_if_forced = if (@hasDecl(Spec, "skip_prior_if_forced")) Spec.skip_prior_if_forced else true;
    const skip_verify_obs_in_test = if (@hasDecl(Spec, "skip_verify_obs_in_test")) Spec.skip_verify_obs_in_test else true;
    const max_rows: usize = group_policy.max_rows;

    return struct {
        pub const SeatedHooks = if (has_seated) struct {
            pub const Model = *ModelT;
            pub const log_tag = Spec.prefix_log_tag;
            pub const prefix = Spec.prefix_mod;
            pub fn modelOf(xfm: *const Trunk) ?Model {
                const st = xfm.arch_state.get(StateT) orelse return null;
                return st.model;
            }
            pub fn slotRequest(slot: *Slot) ?*RequestT {
                return if (slot.request.*) |*r| r.as(arch_tag, RequestT) else null;
            }
            pub fn liveRec(hc: *pc.HotPrefixCache, seat_idx: usize) *Spec.prefix_mod.Live {
                return &(hc.arch.ensure(arch_tag, Spec.prefix_mod.Lives, hc.allocator) catch unreachable).recs[seat_idx];
            }
        } else struct {};
        pub const seated = if (has_seated) group_sched.SeatedPrefix(SeatedHooks) else struct {};
        pub const slotRequest = if (has_seated) SeatedHooks.slotRequest else struct {};

        pub fn facts(config: *const ModelConfig) arch_sched.Facts {
            _ = config;
            return .{ .always_write_through = true };
        }

        pub const writeThrough = if (has_seated) seated.writeThrough else struct {};
        pub const flushResident = if (has_seated) seated.flushResident else struct {};

        pub fn coolerRows(config: *const ModelConfig) arch_sched.CoolerRows {
            if (comptime @hasDecl(Spec, "coolerRows")) return Spec.coolerRows(config);
            const counts = Spec.expertCounts(config);
            const exclusive_why = "its routed experts stream from SSD without multi-row working-set headroom, or its decode runs off Sushi Cooler";
            return arch_sched.joinedCoolerRows(.{
                .expert_resident = config.expert_resident,
                .experts = counts.experts,
                .top_k = counts.top_k,
                .cache_slots = config.expert_cache_slots,
                .on_engine = true,
                .resident_note = Spec.resident_note,
                .streamed_note = "streamed expert cache holds working-set headroom for >= 2 rows; joined rows amortize dense trunk and coalesce SSD fills",
                .streamed_why = exclusive_why,
                .mlx_why = exclusive_why,
            });
        }

        pub fn batches(config: *const ModelConfig) bool {
            return coolerRows(config).rows > 1;
        }

        pub fn allowsHostedNarrow(slot: *const arch_sched.SlotConstView) bool {
            const xfm = slot.model.trunk orelse return false;
            const st = xfm.arch_state.get(StateT) orelse return false;
            const m = st.model orelse return false;
            const p = m.plans orelse return false;
            return group_sched.allowsHostedNarrow(
                slot,
                p.host.narrow_arena != null,
                std.meta.eql(slot.cache.config, p.kv),
                p.drafter != null,
                @intCast(Spec.verify_rows_max),
            );
        }

        pub fn sampleJoinedRows(
            xfm: *Trunk,
            gens: []const *Generator,
            rows: []const mlx.mlx_array,
            params: []sampler.SamplingParams,
            out: []i32,
        ) !bool {
            const st = xfm.arch_state.get(StateT) orelse return false;
            const m = st.model orelse return false;
            const p = m.plans orelse return false;
            return group_sched.sampleJoinedRowsWithCap(xfm, &p.sample, p.joined, m.logits_rows, Spec.sample_joined_cap, gens, rows, params, out);
        }

        pub const max_concurrent_slots: usize = Spec.max_concurrent_slots;

        pub fn rowCap(config: *const ModelConfig) ?usize {
            return group_sched.rowCapFrom(@min(coolerRows(config).rows, max_concurrent_slots));
        }

        pub fn padsBatch(config: *const ModelConfig) bool {
            _ = config;
            return false;
        }

        pub const joined_rows_min: usize = 2;

        pub fn tickClass(slot: *const arch_sched.SlotConstView) arch_sched.TickClass {
            if (comptime @hasDecl(Spec, "tickClass")) return Spec.tickClass(slot, modelBatches);
            return group_sched.drafterTickClass(slot, modelBatches);
        }

        pub fn modelBatches(xfm: *const Trunk) bool {
            if (comptime @hasDecl(Spec, "modelBatches")) return Spec.modelBatches(xfm, batches);
            const st = xfm.arch_state.get(StateT) orelse return false;
            const m = st.model orelse return false;
            return m.serves_requests;
        }

        pub fn readyToBatch(xfm: *const Trunk, ctx: *ForwardCtx) bool {
            if (comptime @hasDecl(Spec, "readyToBatch")) return Spec.readyToBatch(xfm, ctx);
            const st = xfm.arch_state.get(StateT) orelse return true;
            const m = st.model orelse return true;
            if (!m.serves_requests) return true;
            const r = state_mod.requestOf(ctx) orelse return false;
            return r.pos > 0;
        }

        pub fn batchArm(xfm: *Trunk, ctxs: []const *ForwardCtx) ?arch_sched.BatchArm {
            if (comptime @hasDecl(Spec, "batchArm")) return Spec.batchArm(xfm, ctxs, readyToBatch, rowCap);
            for (ctxs) |ctx| if (!readyToBatch(xfm, ctx)) return null;
            return .{ .moe_positions = false, .advances_offset = true };
        }

        pub fn joinedCap(xfm: *const Trunk, m: *const ModelT) usize {
            if (comptime @hasDecl(Spec, "joinedCap")) return Spec.joinedCap(xfm, m, coolerRows);
            if (m.plans) |p| return p.joined;
            const cfg_cap = coolerRows(&xfm.config).rows;
            if (cfg_cap > 1) return cfg_cap;
            return Spec.defaultJoinedCap();
        }

        pub fn slotMaxDrafts(gen: *const Generator, block_drafts: usize, cap: usize, n: usize, cost: *const group_policy.GroupCost) usize {
            return group_sched.slotMaxDraftsForGroup(gen, block_drafts, @intCast(Spec.verify_rows_max), cap, n, cost);
        }

        pub fn groupDraftPlanWidth(block_drafts: usize, cap: usize, nd: usize, max_needed_d: usize) usize {
            const plan_w: usize = if (nd >= 2) Spec.plan_mod.groupDraftWidth(block_drafts, cap, nd) else block_drafts;
            return @min(plan_w, max_needed_d);
        }

        pub fn dropVerify(xfm: *Trunk, ctx: *ForwardCtx, reset: bool) void {
            const st = xfm.arch_state.get(StateT) orelse return;
            const m = st.model orelse return;
            const r = state_mod.requestOf(ctx) orelse return;
            if (tpCanLead()) {
                tp.leader.dropGroup(reqIdFor(r)) catch {};
            }
            const lent = m.lend(r);
            defer lent.end();
            state_mod.dropVerifyReq(m, r, false);
            if (reset) {
                m.reset();
                ctx.cache.step = 0;
            }
        }

        pub const JoinedForwardHooks = if (has_plan) struct {
            pub const Model = *ModelT;
            pub const Request = *RequestT;
            pub const Seg = Spec.Seg;
            pub const Group = Spec.Group;
            pub const DraftScope = group_sched.BlockDraftScope(Spec.Draft);
            pub const beginJoined = Spec.plan_mod.beginJoined;
            pub const endJoined = Spec.plan_mod.endJoined;
            pub const beginJoinedGroups = Spec.plan_mod.beginJoinedGroups;
            pub const endJoinedGroups = Spec.plan_mod.endJoinedGroups;
            pub const extendRows = Spec.extendRows;
            pub const extendGroups = Spec.extendGroups;
            pub const writeGroupBlock = Spec.writeGroupBlock;
        } else struct {};
        pub const joined_fwd = if (has_plan) group_sched.JoinedForward(JoinedForwardHooks) else struct {};

        pub const GroupTraits = struct {
            pub const Model = *ModelT;
            pub const Request = *RequestT;
            pub const Rounds = drafter_mod.rounds;
            pub const cost_policy = Spec.cost_policy;
            pub const joined_rows_min: usize = 2;
            pub const deferred_tick_obs: bool = true;
            pub const uniform_widths_in_test: bool = if (@hasDecl(Spec, "uniform_widths_in_test")) Spec.uniform_widths_in_test else true;
            pub const NoModelErr = Spec.ModelMissingErr;
            pub const NoRequestErr = Spec.NoRequestErr;
            pub const NoGeneratorErr = Spec.NoGeneratorErr;
            pub const RowsWidthErr = Spec.RowsWidthErr;
            pub const DraftScope = if (use_piecewise)
                PiecewiseDraftScope(Spec.Draft, max_concurrent_slots, @intCast(Spec.verify_rows_max))
            else
                group_sched.BlockDraftScope(Spec.Draft);

            pub fn modelOf(xfm: *const Trunk) ?Model {
                const st = xfm.arch_state.get(StateT) orelse return null;
                return st.model;
            }

            pub fn groupSched(xfm: *Trunk) *group_policy.GroupSchedState {
                return &xfm.arch_state.ensure(arch_tag, StateT).group_sched;
            }

            pub fn requestOf(ctx: *const ForwardCtx) ?Request {
                return state_mod.requestOf(ctx);
            }

            pub fn hasDrafter(xfm: *const Trunk) bool {
                if (comptime @hasDecl(Spec, "hasDrafter")) return Spec.hasDrafter(xfm, modelOf);
                const st = xfm.arch_state.get(StateT) orelse return false;
                return st.drafter != null;
            }

            pub const groupsOnForTest = Spec.groupsOnForTest;

            pub fn groupsAllowed(xfm: *const Trunk) bool {
                return hasDrafter(xfm) and (!build_options.test_seams or Spec.groupsOnForTest());
            }

            pub fn joinedCap(xfm: *const Trunk, m: Model) usize {
                if (comptime @hasDecl(Spec, "joinedCap")) return Spec.joinedCap(xfm, m, coolerRows);
                return @This().joinedCapImpl(xfm, m);
            }

            fn joinedCapImpl(xfm: *const Trunk, m: Model) usize {
                if (m.plans) |p| return p.joined;
                const cfg_cap = coolerRows(&xfm.config).rows;
                if (cfg_cap > 1) return cfg_cap;
                return Spec.defaultJoinedCap();
            }

            pub fn plainRowsCap(m: Model) usize {
                return Spec.plainRowsCap(m);
            }

            pub fn draftBlockLen(m: Model) usize {
                return Spec.draftBlockLen(m);
            }

            pub fn groupFitsCap(m: Model, cap: usize, n: usize) bool {
                if (comptime @hasDecl(Spec, "groupFitsCap")) return Spec.groupFitsCap(m, cap, n);
                return n <= max_concurrent_slots and Spec.groupBudget(Spec.draftBlockLen(m), cap, n) >= 2;
            }

            pub fn groupEligible(gen: *const Generator) bool {
                if (comptime @hasDecl(Spec, "groupEligible")) return Spec.groupEligible(gen);
                return drafter_mod.groupEligible(gen);
            }

            pub fn slotReadyToDraft(m: Model, gen: *const Generator, ctx: *const ForwardCtx, req: Request) bool {
                if (comptime @hasDecl(Spec, "slotReadyToDraft")) return Spec.slotReadyToDraft(m, gen, ctx, req, groupEligible);
                return m.keep_hidden and group_sched.slotWantsGroupDraft(gen, groupEligible(gen)) and m.hasHandover(req);
            }

            pub fn lmHeadNaxEligible(m: Model) bool {
                return Spec.lmHeadNaxEligible(m);
            }

            pub fn hasOpenVerify(req: Request) bool {
                return req.verify != null;
            }

            pub fn requestPos(req: Request) ?usize {
                if (comptime @hasDecl(Spec, "requestPos")) return Spec.requestPos(req);
                return req.pos;
            }

            pub fn samplePlanned(m: Model, scope: *const DraftScope) bool {
                if (comptime @hasDecl(Spec, "samplePlanned")) return Spec.samplePlanned(m, scope);
                return if (m.plans) |p| p.sample.planned else false;
            }

            pub fn verdictStream(_: *Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
                return s;
            }

            pub fn resetRequest(m: Model, req: Request) void {
                if (comptime @hasDecl(Spec, "resetRequest")) return Spec.resetRequest(m, req);
                const lent = m.lend(req);
                defer lent.end();
                m.reset();
            }

            pub fn dropGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, rollback_reset: bool) void {
                if (comptime @hasDecl(Spec, "dropGroupVerify")) return Spec.dropGroupVerify(xfm, ctx, rollback_reset);
                dropVerify(xfm, ctx, rollback_reset);
            }

            pub fn onPlainForwardEnter(_: *group_policy.GroupSchedState, _: usize) void {
                if (build_options.test_seams) state_mod.joined_ticks_for_test += 1;
            }

            pub inline fn forwardPlainSlots(
                allocator: std.mem.Allocator,
                xfm: *Trunk,
                m: Model,
                batch: []const *Slot,
                next_tokens: []const u32,
                reqs: []const Request,
                nax_ok: bool,
                eval_timer: ?*io_util.Stopwatch,
                forwarded: *bool,
            ) !group_sched.PlainForwardRaw {
                if (comptime @hasDecl(Spec, "forwardPlainSlots")) {
                    return Spec.forwardPlainSlots(allocator, xfm, m, batch, next_tokens, reqs, nax_ok, eval_timer, forwarded);
                }
                return forwardPlain(allocator, xfm, m, next_tokens, reqs, nax_ok, eval_timer, forwarded);
            }

            pub fn forwardPlain(
                allocator: std.mem.Allocator,
                xfm: *Trunk,
                m: Model,
                next_tokens: []const u32,
                reqs: []const Request,
                nax_ok: bool,
                eval_timer: ?*io_util.Stopwatch,
                forwarded: *bool,
            ) !group_sched.PlainForwardRaw {
                if (comptime @hasDecl(Spec, "forwardPlain")) {
                    return Spec.forwardPlain(allocator, xfm, m, next_tokens, reqs, nax_ok, eval_timer, forwarded);
                }
                if (tp.isLost()) return error.TpLost;
                if (tpCanLead()) {
                    if (reqs.len > max_rows) return Spec.RowsWidthErr;
                    var segs: [max_rows]tp.ForwardRowSeg = undefined;
                    var single_toks: [max_rows][1]u32 = undefined;
                    for (reqs, next_tokens, 0..) |req, tok, i| {
                        markTpLed(req);
                        single_toks[i] = .{tok};
                        segs[i] = .{ .rid = reqIdFor(req), .ids = &single_toks[i] };
                    }
                    try tp.leader.forwardRowsSegs(allocator, segs[0..reqs.len], 0);
                }
                return joined_fwd.forwardPlain(allocator, xfm, m, next_tokens, reqs, nax_ok, eval_timer, forwarded);
            }

            fn verifyCurve(cost: *const group_policy.GroupCost, n: usize, cap: usize) ?group_sched.VerifyCurve {
                if (!free_narrow_widths or cost.stream_mode or cap <= 16 or !exl3.kernels.gemmNaxOn()) return null;
                return residentCurve(drafter_mod.verifyCurve(n) orelse return null, n, cap);
            }

            pub fn allocateWidths(
                cost: *const group_policy.GroupCost,
                n: usize,
                cap: usize,
                mins: []const usize,
                maxs: []const usize,
                probs: []const []const f32,
                rows: []usize,
                census: *group_policy.AllocCensus,
            ) void {
                if (comptime use_piecewise) {
                    return group_policy.allocateGroupWidthsWithCensus(n, cap, cost.plainAt(n), cost.row_ms, mins, maxs, probs, rows, census);
                }
                if (!free_narrow_widths) return group_sched.allocateTemplateWidths(cost, n, cap, mins, maxs, probs, rows, census);
                const curve = verifyCurve(cost, n, cap);
                group_sched.allocateFreeWidths(cost, n, cap, mins, maxs, probs, rows, census, curve);
            }
            pub const resident_predraft: bool = if (@hasDecl(Spec, "resident_predraft")) Spec.resident_predraft else true;

            fn tryCopy(allocator: std.mem.Allocator, gen: *Generator, arm: drafter_round.CopyArm, max_d: usize, cap: usize, n: usize, copy_only: bool, scope: *DraftScope) !bool {
                if (!gen.drafter_copy or gen.opts.lookup_disabled or group_sched.slotForcesDraft(gen)) return false;
                if (gen.prompt_ids_owned.len + gen.generated_ids.items.len < @import("../mtp_lookup.zig").NGRAM - 1) return false;
                const d = scope.n_copy;
                const ids = &scope.copy_ids[d];
                ids[0] = gen.next_token_id;
                const result = group_policy.probeGroupCopy(try gen.ensureLookupIndex(allocator), ids[0], &gen.drafter_copy_backoff, .{
                    .verify_rows_cap = @min(arm.exact_rows, gen.drafter_copy_rows orelse arm.exact_rows, gen.drafter_policy.range.max_rows, arm.block + 1),
                    .rem_tokens = gen.max_tokens -| gen.completion_tokens,
                    .cap = cap,
                    .n = n,
                    .stage_max_d = max_d,
                    .min_d = 1,
                    .copy_narrow = drafter_mod.copy_narrow,
                    .max_drafts_cap = Rounds.max_drafts,
                    .copy_only = copy_only,
                }, ids[1..]);
                if (result.len == 0) return false;
                const rows = Rounds.roundRows(gen, ids[0 .. result.len + 1], result.len + 1);
                if (rows < 2) return false;
                scope.copy_len[d] = rows;
                scope.copy_strong[d] = result.strong;
                return true;
            }

            fn draftGroupPiecewise(
                sch: BatchCtx,
                allocator: std.mem.Allocator,
                xfm: *Trunk,
                m: Model,
                gs: *group_policy.GroupSchedState,
                batch: []const *Slot,
                ctxs: []const *ForwardCtx,
                reqs: []const Request,
                wants: []const bool,
                cap: usize,
                copy_only: bool,
                scope: *DraftScope,
            ) !?group_policy.PlainReason {
                const max_batch = max_concurrent_slots;
                const depth = Spec.draft_depth;
                const verify_max: usize = @intCast(Spec.verify_rows_max);
                gs.cost.sunk_draft_ms = 0;
                if (comptime @hasDecl(Spec, "prepareDraftScope")) Spec.prepareDraftScope(m, batch, scope);
                const n = batch.len;
                const copy_arm = drafter_mod.Hooks.copyArm(xfm);
                const layout_exact = copy_arm != null;
                const stream_exact = Spec.streamExact(m, layout_exact);
                var copy_draft_lens: [max_batch]usize = undefined;
                var n_copy: usize = 0;

                var greedy_slot_idx: [max_batch]usize = undefined;
                var greedy_reqs: [max_batch]Request = undefined;
                var greedy_ids: [max_batch]u32 = undefined;
                var greedy_min_d: [max_batch]usize = undefined;
                var greedy_max_d: [max_batch]usize = undefined;
                var greedy_priors: [max_batch]f32 = undefined;
                var greedy_forced: [max_batch]bool = @splat(false);
                var greedy_copy_elig: [max_batch]bool = @splat(false);
                var greedy_copy_vmax: [max_batch]usize = @splat(0);
                var greedy_n: usize = 0;
                var max_greedy_limit: usize = 0;
                var any_greedy_forced = false;

                for (batch, ctxs, reqs, wants, 0..) |slot, ctx, req, want, i| {
                    if (!want) continue;
                    const gen = slot.decodeState() orelse return NoGeneratorErr;
                    const room = Spec.slotRoom(req);
                    const limit = group_sched.slotMaxDraftsForGroup(gen, depth, @min(room, verify_max), cap, n, &gs.cost);
                    if (limit == 0) continue;
                    var min_d: usize = 1;
                    switch (gen.drafter_diag) {
                        .rows => |r| min_d = @min(limit, @max(@as(usize, 1), r -| 1)),
                        .off, .log => min_d = @min(limit, @max(@as(usize, 1), gen.drafter_policy.range.min_rows -| 1)),
                        .sweep => {},
                    }
                    const copy_elig = Spec.slotCopyEligible(gen, stream_exact, layout_exact);
                    const copy_v_max: usize = if (copy_elig)
                        @min(room, verify_max, copy_arm.?.exact_rows, gen.drafter_copy_rows orelse verify_max, gen.drafter_policy.range.max_rows)
                    else
                        0;
                    if (copy_elig) {
                        const idx = try gen.ensureLookupIndex(allocator);
                        const res = group_policy.probeGroupCopy(idx, gen.next_token_id, &gen.drafter_copy_backoff, .{
                            .verify_rows_cap = copy_v_max,
                            .rem_tokens = gen.max_tokens -| gen.completion_tokens,
                            .cap = cap,
                            .n = n,
                            .stage_max_d = limit,
                            .min_d = min_d,
                            .copy_narrow = drafter_mod.Hooks.copy_narrow,
                            .max_drafts_cap = depth,
                            .copy_only = copy_only,
                        }, scope.ids_buf[n_copy][1..]);
                        if (res.len > 0) {
                            scope.ids_buf[n_copy][0] = gen.next_token_id;
                            scope.ids_len[n_copy] = 1 + res.len;
                            scope.mtp_drafts[n_copy] = 0;
                            scope.block_idx[n_copy] = null;
                            scope.is_copy[n_copy] = true;
                            scope.strong[n_copy] = res.strong;
                            scope.slot_draft_idx[i] = n_copy;
                            copy_draft_lens[n_copy] = res.len;
                            n_copy += 1;
                            continue;
                        }
                    }
                    if (copy_only) continue;
                    try Spec.checkDraftReady(req, ctx);
                    const forced = group_sched.slotForcesDraft(gen);
                    greedy_slot_idx[greedy_n] = i;
                    greedy_reqs[greedy_n] = req;
                    greedy_ids[greedy_n] = gen.next_token_id;
                    greedy_min_d[greedy_n] = min_d;
                    greedy_max_d[greedy_n] = limit;
                    greedy_priors[greedy_n] = gen.drafter_policy.group_accept_prior;
                    greedy_forced[greedy_n] = forced;
                    greedy_copy_elig[greedy_n] = copy_elig;
                    greedy_copy_vmax[greedy_n] = copy_v_max;
                    max_greedy_limit = @max(max_greedy_limit, limit);
                    if (forced) any_greedy_forced = true;
                    greedy_n += 1;
                }
                if (n_copy == 0 and greedy_n == 0) return if (copy_only) .gate else .ineligible;

                const eff_cap = if (any_greedy_forced) cap else gs.cost.effectiveRowCap(n, cap);
                const greedy_cap = group_policy.dsparkDraftCapWithCopy(eff_cap, n, greedy_n, copy_draft_lens[0..n_copy]);
                if (n_copy == 0 and greedy_cap == 0) return .cap;

                var greedy_widths_u32: [max_batch]u32 = undefined;
                var greedy_limits: [max_batch]usize = undefined;
                if (greedy_n > 0 and greedy_cap > 0) {
                    const cliff_cap = cliffAwareDraftWidth(depth, &gs.cost, n, eff_cap, greedy_priors[0..greedy_n], max_greedy_limit, any_greedy_forced);
                    for (greedy_max_d[0..greedy_n], greedy_min_d[0..greedy_n]) |*hi, *lo| {
                        hi.* = @min(hi.*, cliff_cap);
                        lo.* = @min(lo.*, hi.*);
                    }
                    if (gs.shouldSkipPredraft(n, eff_cap, greedy_priors[0..greedy_n], greedy_max_d[0..greedy_n], any_greedy_forced, false)) {
                        if (n_copy == 0) {
                            gs.tick_predraft_skip = true;
                            return .gain;
                        }
                        for (greedy_slot_idx[0..greedy_n]) |si| {
                            if (si < max_rows) scope.predraft_gated_slots[si] = true;
                        }
                        greedy_n = 0;
                    } else {
                        const min_prior = gs.predraftSlotMinPrior(n, any_greedy_forced);
                        group_policy.allocateDraftWidthsWithFloor(
                            greedy_n,
                            greedy_cap,
                            greedy_min_d[0..greedy_n],
                            greedy_max_d[0..greedy_n],
                            greedy_priors[0..greedy_n],
                            greedy_forced[0..greedy_n],
                            min_prior,
                            gs.draft_rr,
                            greedy_widths_u32[0..greedy_n],
                        );
                        var n_active: usize = 0;
                        for (0..greedy_n) |k| {
                            if (greedy_widths_u32[k] == 0) {
                                const si = greedy_slot_idx[k];
                                if (si < max_rows) scope.predraft_gated_slots[si] = true;
                                continue;
                            }
                            if (n_active != k) {
                                greedy_slot_idx[n_active] = greedy_slot_idx[k];
                                greedy_reqs[n_active] = greedy_reqs[k];
                                greedy_ids[n_active] = greedy_ids[k];
                                greedy_copy_elig[n_active] = greedy_copy_elig[k];
                                greedy_copy_vmax[n_active] = greedy_copy_vmax[k];
                            }
                            greedy_limits[n_active] = greedy_widths_u32[k];
                            n_active += 1;
                        }
                        greedy_n = n_active;
                        if (greedy_n == 0 and n_copy == 0) {
                            gs.tick_predraft_skip = true;
                            return .gain;
                        }
                    }
                }

                if (greedy_n == 0 or greedy_cap == 0) {
                    scope.n_drafting = n_copy;
                    scope.n_mtp_blocks = 0;
                    scope.draft_ns = 0;
                    return null;
                }
                gs.draft_rr +%= 1;

                var timer = io_util.Stopwatch.init(sch.io);
                try Spec.draftBatch(
                    m,
                    greedy_reqs[0..greedy_n],
                    greedy_ids[0..greedy_n],
                    greedy_limits[0..greedy_n],
                    scope.blocks[0..greedy_n],
                    &scope.n_mtp_blocks,
                );
                scope.draft_ns = timer.read();
                gs.cost.sunk_draft_ms = @as(f64, @floatFromInt(scope.draft_ns)) / 1e6;

                const explicit_depth = @import("../mtp_depth_bounds.zig").shared().active.explicit();
                for (0..greedy_n) |k| {
                    const d = n_copy + k;
                    const slot_i = greedy_slot_idx[k];
                    const src_ids = scope.blocks[k].ids;
                    const w: usize = @min(src_ids.len -| 1, scope.blocks[k].conf.len);
                    const total_len: usize = @min(1 + w, src_ids.len, scope.ids_buf[d].len);
                    @memcpy(scope.ids_buf[d][0..total_len], src_ids[0..total_len]);
                    scope.ids_len[d] = total_len;
                    scope.mtp_drafts[d] = total_len -| 1;
                    scope.block_idx[d] = k;
                    scope.is_copy[d] = false;
                    scope.strong[d] = false;
                    scope.slot_draft_idx[slot_i] = d;

                    if (greedy_copy_elig[k] and !explicit_depth and greedy_copy_vmax[k] > total_len) {
                        const gen = batch[slot_i].decodeState().?;
                        const arm = copy_arm.?;
                        const idx = try gen.ensureLookupIndex(allocator);
                        const ext = group_policy.probeGroupCopyExtend(
                            idx,
                            scope.ids_buf[d][0..total_len],
                            @min(arm.block, depth),
                            greedy_copy_vmax[k],
                            gen.max_tokens -| gen.completion_tokens,
                            cap,
                            n,
                            depth,
                            scope.ids_buf[d][total_len..],
                        );
                        if (ext.len > 0) {
                            scope.ids_len[d] = total_len + ext.len;
                            scope.strong[d] = ext.strong;
                        }
                    }
                }
                scope.n_drafting = n_copy + greedy_n;
                return null;
            }

            pub fn draftGroupWithCopy(
                sch: BatchCtx,
                allocator: std.mem.Allocator,
                xfm: *Trunk,
                m: Model,
                gs: *group_policy.GroupSchedState,
                batch: []const *Slot,
                ctxs: []const *ForwardCtx,
                reqs: []const Request,
                wants_draft: []const bool,
                cap: usize,
                copy_only: bool,
                scope: *DraftScope,
            ) !?group_policy.PlainReason {
                if (comptime use_piecewise) {
                    return draftGroupPiecewise(sch, allocator, xfm, m, gs, batch, ctxs, reqs, wants_draft, cap, copy_only, scope);
                }
                gs.cost.sunk_draft_ms = 0;
                const block_drafts = Spec.draftBlockLen(m);
                if (block_drafts == 0) return .ineligible;
                const n = batch.len;
                const arm = if (build_options.test_seams) null else drafter_mod.copyArm(xfm);
                var draft_ctxs: [max_rows]*ForwardCtx = undefined;
                var draft_t1s: [max_rows]u32 = undefined;
                var draft_slot_idx: [max_rows]usize = undefined;
                var priors: [max_rows]f32 = undefined;
                var limits: [max_rows]usize = undefined;
                var forced = false;
                var candidates: usize = 0;
                for (batch, 0..) |slot, i| {
                    if (!wants_draft[i]) continue;
                    const gen = slot.decodeState().?;
                    const max_d = slotMaxDrafts(gen, block_drafts, cap, n, &gs.cost);
                    if (max_d == 0) continue;
                    if (arm) |a| {
                        if (try tryCopy(allocator, gen, a, max_d, cap, n, copy_only, scope)) {
                            scope.slot_draft_idx[i] = scope.n_copy;
                            scope.slot_max_d[i] = scope.copy_len[scope.n_copy] - 1;
                            scope.n_copy += 1;
                            scope.n_drafting = scope.n_copy;
                            continue;
                        }
                    }
                    if (copy_only) continue;
                    forced = forced or group_sched.slotForcesDraft(gen);
                    draft_slot_idx[candidates] = i;
                    priors[candidates] = gen.drafter_policy.group_accept_prior;
                    limits[candidates] = max_d;
                    candidates += 1;
                }
                const copies = scope.n_copy;
                if (candidates == 0) return if (copies > 0) null else if (copy_only) .gate else .ineligible;

                const max_needed_d = std.mem.max(usize, limits[0..candidates]);
                const planned = groupDraftPlanWidth(block_drafts, cap, candidates, max_needed_d);
                if (planned == 0) return if (copies > 0) null else .cap;
                for (limits[0..candidates]) |*lim| lim.* = @min(lim.*, planned);
                const resident_curve = verifyCurve(&gs.cost, n, cap) != null;
                const floor: ?f64 = if (build_options.test_seams) 0 else predraftFloor(gs, n, cap, priors[0..candidates], limits[0..candidates], forced, resident_curve);
                var nd: usize = 0;
                var draft_w: usize = 0;
                for (draft_slot_idx[0..candidates], 0..) |i, k| {
                    if (floor == null or !(priors[k] >= floor.?)) {
                        scope.predraft_gated[i] = true;
                        continue;
                    }
                    scope.slot_draft_idx[i] = copies + nd;
                    scope.slot_max_d[i] = limits[k];
                    draft_ctxs[nd] = ctxs[i];
                    draft_t1s[nd] = batch[i].decodeState().?.next_token_id;
                    draft_slot_idx[nd] = i;
                    priors[nd] = priors[k];
                    limits[nd] = limits[k];
                    draft_w = @max(draft_w, limits[k]);
                    nd += 1;
                }
                if (nd == 0) {
                    if (copies > 0) return null;
                    gs.tick_predraft_skip = true;
                    return .gain;
                }
                if (free_narrow_widths and resident_curve and !forced and nd >= 5 and cap > Spec.plan_mod.group_draft_target_rows) {
                    draft_w = residentDraftWidth(Spec.plan_mod.group_draft_target_rows, priors[0..nd], limits[0..nd]);
                    for (draft_slot_idx[0..nd]) |i| scope.slot_max_d[i] = @min(scope.slot_max_d[i], draft_w);
                }
                const blocks = scope.blocks[copies..][0..nd];
                var draft_timer = io_util.Stopwatch.init(sch.io);
                if (comptime build_options.test_seams and @hasDecl(Spec, "onTestDraftBatch")) {
                    Spec.onTestDraftBatch(draft_w);
                }
                try drafter_mod.draftBatch(xfm, draft_ctxs[0..nd], draft_t1s[0..nd], draft_w, blocks);
                scope.n_drafting = copies + nd;
                scope.draft_ns = draft_timer.read();
                gs.cost.sunk_draft_ms = @as(f64, @floatFromInt(scope.draft_ns)) / 1e6;

                if (comptime build_options.test_seams and @hasDecl(Spec, "afterTestDraftBatch")) {
                    Spec.afterTestDraftBatch(batch, reqs, draft_slot_idx[0..nd], blocks);
                }
                return null;
            }

            pub fn fillSlotBounds(
                m: Model,
                gs: *const group_policy.GroupSchedState,
                batch: []const *Slot,
                scope: *const DraftScope,
                cap: usize,
                n: usize,
                min_rows_slot: []usize,
                max_rows_slot: []usize,
                prob_buf: *[max_rows][max_rows]f32,
                prob_slices: [][]const f32,
                desired_rows: []usize,
            ) void {
                if (comptime use_piecewise) {
                    for (batch, 0..) |slot, i| {
                        const d = scope.slot_draft_idx[i] orelse continue;
                        const gen = slot.decodeStateConst().?;
                        const ids = scope.idsFor(d);
                        const cut = Rounds.roundRows(gen, ids, ids.len);
                        const width = @import("../mtp_plan.zig").rowsThroughId(ids[0..cut], gen.drafter_round_ends_at);
                        max_rows_slot[i] = width;
                        min_rows_slot[i] = group_sched.minRowsForDiag(gen, width, cap / n);
                        const n_drafts = width -| 1;
                        const probs = prob_buf[i][0..n_drafts];
                        if (scope.isCopy(d)) {
                            @memset(probs, gs.copy_accept.probability(scope.strong[d]));
                        } else {
                            const conf = scope.confFor(d);
                            const n_conf = @min(n_drafts, conf.len);
                            for (0..n_conf) |j| {
                                probs[j] = gs.calib.probability(group_policy.unitProbF32(group_policy.sigmoidF32(conf[j])));
                            }
                            if (n_drafts > n_conf) {
                                @memset(probs[n_conf..n_drafts], gs.copy_accept.probability(scope.strong[d]));
                            }
                        }
                        prob_slices[i] = probs;
                    }
                    return;
                }
                const block_drafts = Spec.draftBlockLen(m);
                const budget = Spec.groupBudget(block_drafts, cap, n);
                const use_narrow = !free_narrow_widths and m.plans != null;
                var narrow_templates: [Spec.plan_mod.max_group_templates][max_rows]u16 = undefined;
                const n_narrow_tpl: usize = if (use_narrow) Spec.plan_mod.groupWidthTemplates(block_drafts, cap, n, &narrow_templates) else 0;
                var draft_ids: [max_rows][]const u32 = undefined;
                var draft_confs: [max_rows][]const f32 = undefined;
                for (0..scope.n_drafting) |d| {
                    draft_ids[d] = scope.idsFor(d);
                    draft_confs[d] = scope.confFor(d);
                }
                group_sched.fillTemplateSlotBounds(
                    gs,
                    batch,
                    scope.slot_draft_idx[0..n],
                    scope.slot_max_d[0..n],
                    draft_ids[0..scope.n_drafting],
                    draft_confs[0..scope.n_drafting],
                    budget,
                    cap,
                    use_narrow,
                    narrow_templates[0..n_narrow_tpl],
                    min_rows_slot,
                    max_rows_slot,
                    prob_buf,
                    prob_slices,
                    desired_rows,
                );
                for (scope.slot_draft_idx[0..n], 0..) |idx, i| {
                    const d = idx orelse continue;
                    if (!scope.isCopy(d)) continue;
                    const probs = prob_buf[i][0..@min(max_rows_slot[i] -| 1, max_rows)];
                    @memset(probs, gs.copy_accept.probability(scope.copy_strong[d]));
                    prob_slices[i] = probs;
                }
            }

            pub fn finalizeWidths(
                m: Model,
                gs: *group_policy.GroupSchedState,
                n: usize,
                cap: usize,
                any_forced: bool,
                min_rows_slot: []const usize,
                max_rows_slot: []const usize,
                prob_slices: []const []const f32,
                desired_rows: []const usize,
                perm: []usize,
                final_rows: []usize,
            ) group_sched.FinalizeWidthsDecision {
                if (comptime use_piecewise) {
                    return group_sched.finalizePiecewiseWidths(
                        gs,
                        n,
                        cap,
                        any_forced,
                        min_rows_slot,
                        max_rows_slot,
                        prob_slices,
                        final_rows,
                        .{ .sort_perm = perm },
                    );
                }
                const use_narrow = !free_narrow_widths and m.plans != null;
                var narrow_templates: [Spec.plan_mod.max_group_templates][max_rows]u16 = undefined;
                const n_narrow_tpl: usize = if (use_narrow) Spec.plan_mod.groupWidthTemplates(Spec.draftBlockLen(m), cap, n, &narrow_templates) else 0;
                const refused_cb = if (@hasDecl(Spec, "noteGroupsRefused")) Spec.noteGroupsRefused else null;
                return group_sched.finalizeTemplateWidths(
                    gs,
                    n,
                    cap,
                    any_forced,
                    use_narrow,
                    narrow_templates[0..n_narrow_tpl],
                    min_rows_slot,
                    max_rows_slot,
                    prob_slices,
                    desired_rows,
                    perm,
                    final_rows,
                    refused_cb,
                );
            }

            pub fn beginGroupVerify(xfm: *Trunk, ctx: *ForwardCtx, ids: []const u32) !void {
                return drafter_mod.beginGroupVerify(xfm, ctx, ids);
            }

            pub fn onVerifyForwardEnter(
                gs: *group_policy.GroupSchedState,
                n: usize,
                _: usize,
                _: usize,
                perm: []const usize,
                final_rows: []const usize,
            ) void {
                if (build_options.test_seams) {
                    state_mod.joined_ticks_for_test += 1;
                    Spec.incGroupTicksForTest();
                }
                if (!build_options.test_seams and !gs.group_logged) {
                    gs.group_logged = true;
                    var widths: [max_rows]u16 = undefined;
                    for (0..n) |k| widths[k] = @intCast(final_rows[perm[k]]);
                    log.info(Spec.group_engaged_log ++ ": {d} slots (widths {any})\n", .{ n, widths[0..n] });
                }
            }

            pub fn forwardVerify(
                xfm: *Trunk,
                m: Model,
                reqs: []const Request,
                perm: []const usize,
                seg_ids: []const []const u32,
                total_rows: usize,
                nax_ok: bool,
                scope: *const DraftScope,
                rollback_reset: *bool,
                views_out: []mlx.mlx_array,
            ) !mlx.mlx_array {
                if (comptime @hasDecl(Spec, "forwardVerify")) {
                    return Spec.forwardVerify(xfm, m, reqs, perm, seg_ids, total_rows, nax_ok, scope, rollback_reset, views_out);
                }
                if (tp.isLost()) return error.TpLost;
                if (tpCanLead()) {
                    if (reqs.len > max_rows) return Spec.RowsWidthErr;
                    var segs: [max_rows]tp.ForwardRowSeg = undefined;
                    for (0..reqs.len) |k| {
                        const orig = perm[k];
                        markTpLed(reqs[orig]);
                        segs[k] = .{ .rid = reqIdFor(reqs[orig]), .ids = seg_ids[orig] };
                    }
                    try tp.leader.forwardRowsSegs(xfm.allocator, segs[0..reqs.len], 0);
                }
                return joined_fwd.forwardVerify(xfm, m, reqs, perm, seg_ids, total_rows, nax_ok, scope, rollback_reset, views_out);
            }

            pub fn finishGroupVerify(
                xfm: *Trunk,
                verify_ctxs: []const *ForwardCtx,
                verify_reqs: []const Request,
                verify_slot_idx: []const usize,
                accepteds: []const usize,
                _: *const DraftScope,
                opened_ctxs: []?*ForwardCtx,
            ) !void {
                if (verify_ctxs.len == 0) return;
                if (tp.isLost()) return error.TpLost;
                if (verify_ctxs.len != accepteds.len or verify_ctxs.len != verify_slot_idx.len or verify_ctxs.len != verify_reqs.len or verify_ctxs.len > max_rows)
                    return if (comptime @hasDecl(Spec, "VerifyWidthErr")) Spec.VerifyWidthErr else Spec.RowsWidthErr;
                if (!tpCanLead()) {
                    for (0..verify_ctxs.len) |vi| {
                        try drafter_mod.finishGroupVerify(xfm, verify_ctxs[vi], accepteds[vi]);
                        opened_ctxs[verify_slot_idx[vi]] = null;
                    }
                    return;
                }
                var entries: [max_rows]tp.FinishGroupEntry = undefined;
                for (verify_reqs, accepteds, 0..) |req, acc, vi| {
                    if (comptime @hasDecl(Spec, "VerifyNotOpenErr")) {
                        const v = if (req.verify) |*vp| vp else return Spec.VerifyNotOpenErr;
                        if (acc >= v.n) return error.SpecDecodeUnsupported;
                    }
                    markTpLed(req);
                    entries[vi] = tp.FinishGroupEntry.initHandle(reqIdFor(req), acc) catch return error.SpecDecodeUnsupported;
                }
                const BatchCtxLocal = struct {
                    xfm: *Trunk,
                    verify_ctxs: []const *ForwardCtx,
                    verify_slot_idx: []const usize,
                    accepteds: []const usize,
                    opened_ctxs: []?*ForwardCtx,
                    led_group: bool = false,

                    fn leadFinish(raw: *anyopaque, fg_entries: []const tp.FinishGroupEntry, flags: u32) anyerror!void {
                        const c: *@This() = @ptrCast(@alignCast(raw));
                        try tp.leader.finishGroup(c.xfm.allocator, fg_entries, flags);
                        c.led_group = true;
                    }
                    fn commitLocal(raw: *anyopaque) anyerror!void {
                        const c: *@This() = @ptrCast(@alignCast(raw));
                        const prev_sup = tp.leadSuppressed();
                        tp.setSuppressLead(true);
                        defer tp.setSuppressLead(prev_sup);
                        for (0..c.verify_ctxs.len) |vi| {
                            drafter_mod.finishGroupVerify(c.xfm, c.verify_ctxs[vi], c.accepteds[vi]) catch |err| {
                                if (c.led_group and tp.on()) tp.markLostWith(err, "cooler_finish_group_local");
                                return err;
                            };
                            c.opened_ctxs[c.verify_slot_idx[vi]] = null;
                        }
                    }
                    fn abortRemaining(raw: *anyopaque) void {
                        const c: *@This() = @ptrCast(@alignCast(raw));
                        const prev_sup = tp.leadSuppressed();
                        if (c.led_group) tp.setSuppressLead(true);
                        defer if (c.led_group) tp.setSuppressLead(prev_sup);
                        for (c.verify_ctxs, c.verify_slot_idx) |ctx, sidx| {
                            if (c.opened_ctxs[sidx] != null) {
                                GroupTraits.dropGroupVerify(c.xfm, ctx, true);
                                c.opened_ctxs[sidx] = null;
                            }
                        }
                    }
                };
                var bctx: BatchCtxLocal = .{
                    .xfm = xfm,
                    .verify_ctxs = verify_ctxs,
                    .verify_slot_idx = verify_slot_idx,
                    .accepteds = accepteds,
                    .opened_ctxs = opened_ctxs,
                };
                var guard = tp.GroupVerifyGuard.armBatch(@ptrCast(&bctx), BatchCtxLocal.abortRemaining);
                defer guard.abortIfUnfinished();
                try guard.finishGroup(entries[0..verify_ctxs.len], 0, @ptrCast(&bctx), BatchCtxLocal.leadFinish, @ptrCast(&bctx), BatchCtxLocal.commitLocal);
            }

            pub fn onPlainSlotAfterDraft(gen: *Generator, draft_idx: ?usize, probs: []const f32) void {
                if (draft_idx != null and probs.len > 0 and (!skip_prior_if_forced or !group_sched.slotForcesDraft(gen)))
                    gen.drafter_policy.observeGroupPrior(probs[0], 1);
            }

            pub fn afterPublishVerifySlot(
                gs: *group_policy.GroupSchedState,
                _: *Slot,
                gen: *Generator,
                _: []const u32,
                conf_slice: []const f32,
                ids: []const u32,
                verdict: Rounds.Verdict,
            ) void {
                if (comptime skip_verify_obs_in_test and build_options.test_seams) return;
                group_sched.observeVerifySlot(gs, gen, conf_slice, ids, @intCast(verdict.accepted), .{
                    .skip_prior_if_forced = skip_prior_if_forced,
                });
            }
        };

        pub const group_rt = group_sched.Runtime(GroupTraits);

        pub fn evalGroupVerdicts(
            xfm: *Trunk,
            batch: []const *Slot,
            verify_slot_idx: []const usize,
            verify_logits: []const mlx.mlx_array,
            verify_ids: []const []const u32,
            planned: bool,
            verdicts_out: []drafter_mod.rounds.Verdict,
        ) !void {
            return group_rt.evalGroupVerdicts(xfm, batch, verify_slot_idx, verify_logits, verify_ids, planned, verdicts_out, null);
        }

        pub fn observeBatchedTick(xfm: *Trunk, tick_ns: u64) void {
            group_rt.observeBatchedTick(xfm, tick_ns);
        }

        pub fn batchedForward(
            sch: BatchCtx,
            allocator: std.mem.Allocator,
            xfm: *Trunk,
            batch: *[]*Slot,
            next_tokens: []const u32,
            ctxs: []const *ForwardCtx,
            rope_offsets: []const u32,
            arm: arch_sched.BatchArm,
            hidden_rows: ?*?[]mlx.mlx_array,
        ) ![]mlx.mlx_array {
            return group_rt.batchedForward(sch, allocator, xfm, batch, next_tokens, ctxs, rope_offsets, arm, hidden_rows);
        }

        pub fn cancelledNeedsCheckpoints() bool {
            return true;
        }

        pub fn restoreTarget(slot: *Slot, xfm: *Trunk) ?arch_sched.RestoreTarget {
            const st = xfm.arch_state.get(StateT) orelse return null;
            const m = st.model orelse return null;
            if (m.serves_requests) {
                std.debug.assert(m.bound == null);
                // `read-only` / `bypass` requests run unseated so they never capture, roll back, or evict an interactive live seat.
                if (!slot.no_store_prefix_cache) if (slotRequest(slot)) |r| if (slot.model.prefix_cache) |hc| {
                    const rule: pc.MediaRule = .{ .vision_key = slot.vision_key, .media_start = slot.media_start, .chain = slot.media_chain };
                    Spec.prefix_mod.seatRequest(hc, m, r, slot.cache.config, slot.full_prompt, slot.has_tools, rule.limits(), slot.request_id);
                };
                _ = m.lendFor(slotRequest(slot));
            }
            {
                if (comptime @hasDecl(Spec, "prepareRestoreRequest")) {
                    Spec.prepareRestoreRequest(m, slot);
                }
                const had = mlx.errorPending();
                defer mlx.dropLatchedErrorUnless(had);
                Spec.prefix_mod.reserveRequest(m, slot.full_prompt.len, slot.max_tokens, group_sched.slotPastEnd(slot, xfm)) catch |e|
                    log.warn(Spec.prefix_log_tag ++ " the request's state was not reserved before its lookup ({t}): its restore reserves it req={d}\n", .{ e, slot.request_id });
            }
            return .{ .rec = arch_prefix.recurrent(arch_tag, m), .log_tag = Spec.prefix_log_tag };
        }

        pub const restorePause = if (has_seated) seated.restorePause else struct {};
        pub const restoreResume = if (has_seated) seated.restoreResume else struct {};
        pub const restoreEnd = if (has_seated) seated.restoreEnd else struct {};
        pub const parkedBesideLive = if (has_seated) seated.parkedBesideLive else struct {};
        pub const parkState = if (has_seated) seated.parkState else struct {};
        pub const publishLive = if (has_seated) seated.publishLive else struct {};
        pub const modelStateBytes = if (has_seated) seated.modelStateBytes else struct {};
        pub const releaseParked = if (has_seated) seated.releaseParked else struct {};
        pub const parkedStateBytes = if (has_seated) seated.parkedStateBytes else struct {};
    };
}

test "CoolerArchKit: appendUniqueWarmSpec deduplicates and filters invalid bounds" {
    const Spec = struct {
        pub const Model = void;
        pub const Request = void;
        pub const Plans = void;
        pub const Readout = enum { last, all, none };
        pub const Seg = void;
        pub const Group = void;
        pub const Drafter = void;
        pub const Draft = void;
        pub const log_tag = "[test-plan]";
        pub const verify_rows_max: c_int = 4;
        pub const max_joined_slots: usize = 16;
        pub const ModelMissingErr = error.ModelMissing;
        pub const JoinedKvUnplannedErr = error.KvUnplanned;
        pub const RowsWidthErr = error.RowsWidth;
    };
    const Exec = PlanExec(Spec);
    const Warm = struct { rows: usize, n: usize, readout: Spec.Readout };
    var list: std.ArrayList(Warm) = .empty;
    defer list.deinit(std.testing.allocator);

    try Exec.appendUniqueWarmSpec(Warm, &list, std.testing.allocator, 16, .{ .rows = 0, .n = 0, .readout = .last });
    try Exec.appendUniqueWarmSpec(Warm, &list, std.testing.allocator, 16, .{ .rows = 5, .n = 0, .readout = .all });
    try Exec.appendUniqueWarmSpec(Warm, &list, std.testing.allocator, 16, .{ .rows = 4, .n = 13, .readout = .all });
    try Exec.appendUniqueWarmSpec(Warm, &list, std.testing.allocator, 16, .{ .rows = 4, .n = 12, .readout = .all });
    try Exec.appendUniqueWarmSpec(Warm, &list, std.testing.allocator, 16, .{ .rows = 4, .n = 12, .readout = .all });
    try std.testing.expectEqual(@as(usize, 1), list.items.len);
    try std.testing.expectEqual(@as(usize, 4), list.items[0].rows);
    try std.testing.expectEqual(@as(usize, 12), list.items[0].n);
}

test "cooler grouped pre-draft gate probes cold and losing resident batches and respects forced widths" {
    var gs: group_policy.GroupSchedState = .{};
    gs.ensure(.default, true);
    const low = [_]f32{ 0.05, 0.05 };
    const limits = [_]usize{ 3, 3 };
    try std.testing.expectEqual(@as(?f64, 0), predraftFloor(&gs, 2, 8, &low, &limits, false, false));
    gs.cost.plain_ms[2] = 10;
    gs.cost.row_ms = 1;
    gs.cost.draft_ms = 2;
    gs.cost.row_samples = 1;
    gs.gates[2].trial = false;
    for (1..group_policy.GroupSchedState.predraft_probe_interval) |_| {
        try std.testing.expect(predraftFloor(&gs, 2, 8, &low, &limits, false, false) == null);
    }
    try std.testing.expectEqual(@as(?f64, 0), predraftFloor(&gs, 2, 8, &low, &limits, false, false));
    try std.testing.expect(predraftFloor(&gs, 2, 8, &.{ 0.95, 0.05 }, &limits, false, false).? > low[1]);
    try std.testing.expectEqual(@as(?f64, 0), predraftFloor(&gs, 2, 8, &low, &limits, true, false));
    try std.testing.expect(!gs.cost.stream_mode);
}

test "cooler resident draft width leaves room for strong slots and respects short limits" {
    var priors: [8]f32 = @splat(0.78);
    var limits: [8]usize = @splat(7);
    for (4..9, [_]usize{ 7, 6, 5, 4, 4 }) |n, expected|
        try std.testing.expectEqual(expected, residentDraftWidth(32, priors[0..n], limits[0..n]));
    priors[7] = 0.95;
    try std.testing.expectEqual(@as(usize, 7), residentDraftWidth(32, &priors, &limits));
    limits[7] = 2;
    try std.testing.expectEqual(@as(usize, 4), residentDraftWidth(32, &priors, &limits));
    @memset(&limits, 2);
    try std.testing.expectEqual(@as(usize, 2), residentDraftWidth(32, &priors, &limits));
    // Non-finite priors must not bypass the 0.4 survival cutoff, and dense batches (> target_rows)
    // with low priors must retain a nonzero share rather than passing draft_w=0 to draftBatch.
    const nan_priors = [_]f32{ std.math.nan(f32), 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 };
    const high_limits: [8]usize = @splat(7);
    try std.testing.expectEqual(@as(usize, 4), residentDraftWidth(32, &nan_priors, &high_limits));
    const dense_priors: [9]f32 = @splat(0.1);
    const dense_limits: [9]usize = @splat(4);
    try std.testing.expectEqual(@as(usize, 1), residentDraftWidth(8, &dense_priors, &dense_limits));
    try std.testing.expectEqual(@as(usize, 0), residentDraftWidth(0, &dense_priors, &dense_limits));
}

test "cooler resident verify prices spare five to eight slots the first spill" {
    const curve: group_sched.VerifyCurve = .{ .plain_ms = 31.2, .at16_ms = 37, .step_ms = 3, .at24_ms = 50, .at32_ms = 60 };
    try std.testing.expectEqual(@as(f64, 6), residentCurve(curve, 4, 32).spill16_ms);
    try std.testing.expectEqual(@as(f64, 0), residentCurve(curve, 5, 32).spill16_ms);
    try std.testing.expectEqual(@as(f64, 0), residentCurve(curve, 8, 32).spill32_ms);
    const priced = residentCurve(curve, 8, 64);
    const cost: group_policy.GroupCost = .{ .row_ms = 0.7, .wide_row_ms = 0.7, .cliff_rows = 16, .sunk_draft_ms = 3.2 };
    const mins: [8]usize = @splat(1);
    const maxs: [8]usize = @splat(5);
    var rows: [8]usize = undefined;
    var census: group_policy.AllocCensus = .{};
    for ([_][]const f32{ &.{ 1, 0.75 }, &.{ 1, 1, 1, 0.8 } }, [_]usize{ 3, 4 }) |tail, width| {
        const probs: [8][]const f32 = @splat(tail);
        group_sched.allocateFreeWidths(&cost, 8, 64, &mins, &maxs, &probs, &rows, &census, priced);
        try std.testing.expectEqual(@as([8]usize, @splat(width)), rows);
    }
}

test "cooler resident pre-draft gate bounds narrow slope without changing observations" {
    const priors: [8]f32 = @splat(0.75);
    const limits: [8]usize = @splat(4);
    for ([_]usize{ 4, 8 }) |n| {
        var gs: group_policy.GroupSchedState = .{};
        gs.ensure(.default, true);
        gs.cost.plain_ms[n] = 30;
        gs.cost.row_samples = 1;
        gs.cost.row_ms = 6;
        gs.cost.draft_ms = 3.2;
        gs.gates[n].trial = false;
        const floor = predraftFloor(&gs, n, 64, priors[0..n], limits[0..n], false, true);
        try std.testing.expect(floor != null and floor.? < priors[0]);
        try std.testing.expectEqual(@as(f64, 6), gs.cost.row_ms);
    }
}

test "cooler reqIdFor and markTpLed respect is_own guard and non-own tp_led tracking" {
    const FakeReq = struct {
        tp_led: bool = false,
        is_own: bool = false,
    };
    var own_req: FakeReq = .{ .is_own = true };
    var slot_req: FakeReq = .{ .is_own = false };

    try std.testing.expectEqual(@as(u64, 0), reqIdFor(&own_req).toU64());
    markTpLed(&own_req);
    try std.testing.expect(!own_req.tp_led);

    try std.testing.expectEqual(@as(u64, @intFromPtr(&slot_req)), reqIdFor(&slot_req).toU64());
    markTpLed(&slot_req);
    try std.testing.expect(slot_req.tp_led);
}

test "cooler runPrefillWithParallelReserve wakes followers before reserveFor and marks TP lost on post-lead errors" {
    const t = std.testing;
    const expectError = @import("../test_expect.zig").expectError;
    const Event = enum { lead, reserve, run, mark_lost };
    const State = struct {
        can_lead: bool = true,
        fail_lead: bool = false,
        fail_reserve: bool = false,
        fail_run: bool = false,
        seen_reserve_u32: u32 = 0,
        seen_reserve_goal: usize = 0,
        lost_err: ?anyerror = null,
        events: [8]Event = undefined,
        n_events: usize = 0,

        fn push(self: *@This(), ev: Event) void {
            self.events[self.n_events] = ev;
            self.n_events += 1;
        }
    };
    const MockHooks = struct {
        pub const Out = u32;
        st: *State,

        pub fn canLead(self: @This()) bool {
            return self.st.can_lead;
        }
        pub fn leadPrefill(self: @This(), reserve_u32: u32) !void {
            self.st.seen_reserve_u32 = reserve_u32;
            self.st.push(.lead);
            if (self.st.fail_lead) return error.TpLost;
        }
        pub fn reserve(self: @This(), goal: usize) !void {
            self.st.seen_reserve_goal = goal;
            self.st.push(.reserve);
            if (self.st.fail_reserve) return error.OutOfMemory;
        }
        pub fn markLost(self: @This(), err: anyerror) void {
            self.st.lost_err = err;
            self.st.push(.mark_lost);
        }
        pub fn run(self: @This()) !u32 {
            self.st.push(.run);
            if (self.st.fail_run) return error.WideFull;
            return 42;
        }
    };

    // 1. Happy path under TP: leadPrefill runs strictly BEFORE reserve and run, carrying reserve_tokens.
    {
        var st: State = .{};
        const out = try runPrefillWithParallelReserve(MockHooks, .{ .st = &st }, 16384);
        try t.expectEqual(@as(u32, 42), out);
        try t.expectEqual(@as(u32, 16384), st.seen_reserve_u32);
        try t.expectEqual(@as(usize, 16384), st.seen_reserve_goal);
        try t.expect(st.lost_err == null);
        try t.expectEqualSlices(Event, &.{ .lead, .reserve, .run }, st.events[0..st.n_events]);
    }

    // 2. Rank-0 reserveFor OOM after leadPrefill MUST call markLost so woken followers never hang.
    {
        var st: State = .{ .fail_reserve = true };
        try expectError(error.OutOfMemory, runPrefillWithParallelReserve(MockHooks, .{ .st = &st }, 65536));
        try t.expectEqual(@as(?anyerror, error.OutOfMemory), st.lost_err);
        try t.expectEqualSlices(Event, &.{ .lead, .reserve, .mark_lost }, st.events[0..st.n_events]);
    }

    // 3. Failure during leadPrefill itself must NOT call reserve/run or double-invoke markLost.
    {
        var st: State = .{ .fail_lead = true };
        try expectError(error.TpLost, runPrefillWithParallelReserve(MockHooks, .{ .st = &st }, 4096));
        try t.expect(st.lost_err == null);
        try t.expectEqualSlices(Event, &.{.lead}, st.events[0..st.n_events]);
    }

    // 4. Failure during run after leadPrefill MUST call markLost.
    {
        var st: State = .{ .fail_run = true };
        try expectError(error.WideFull, runPrefillWithParallelReserve(MockHooks, .{ .st = &st }, 4096));
        try t.expectEqual(@as(?anyerror, error.WideFull), st.lost_err);
        try t.expectEqualSlices(Event, &.{ .lead, .reserve, .run, .mark_lost }, st.events[0..st.n_events]);
    }

    // 5. Non-lead (TP1 / follower): reserve OOM skips leadPrefill and does NOT invoke markLost.
    {
        var st: State = .{ .can_lead = false, .fail_reserve = true };
        try expectError(error.OutOfMemory, runPrefillWithParallelReserve(MockHooks, .{ .st = &st }, 4096));
        try t.expect(st.lost_err == null);
        try t.expectEqualSlices(Event, &.{.reserve}, st.events[0..st.n_events]);
    }

    // 6. Zero reserve_goal skips local reserveFor while still broadcasting leadPrefill(0); >u32 clamps cleanly.
    {
        var st: State = .{};
        _ = try runPrefillWithParallelReserve(MockHooks, .{ .st = &st }, 0);
        try t.expectEqual(@as(u32, 0), st.seen_reserve_u32);
        try t.expectEqualSlices(Event, &.{ .lead, .run }, st.events[0..st.n_events]);

        var st_big: State = .{};
        const over_u32: usize = @as(usize, std.math.maxInt(u32)) + 1024;
        _ = try runPrefillWithParallelReserve(MockHooks, .{ .st = &st_big }, over_u32);
        try t.expectEqual(std.math.maxInt(u32), st_big.seen_reserve_u32);
        try t.expectEqual(over_u32, st_big.seen_reserve_goal);
    }
}

test "CoolerSched slotMaxDrafts uses grouped ladder for resident B=7 drafters" {
    const FakeSpec = struct {
        pub const arch_tag = .qwen4_moe;
        pub const Model = struct {};
        pub const Request = struct {};
        pub const state_mod = struct {
            pub const State = struct {};
        };
        pub const drafter_mod = struct {};
        pub const verify_rows_max: u32 = 8;
        pub const max_concurrent_slots: usize = 8;
    };
    const Sched = CoolerSched(FakeSpec);
    const Policy = @import("../drafter_rows.zig").Policy;
    const cost_res = group_policy.GroupCost.forLoad(.{
        .resident = .{ .base_ms = 24.0, .row_ms = 2.0, .draft_ms = 4.5 },
        .streamed = .{ .base_ms = 35.0, .row_ms = 5.0, .draft_ms = 5.0 },
    }, true);
    try std.testing.expect(!cost_res.allowShortDraftClamp(2));

    var gen: Generator = undefined;
    gen.max_tokens = 256;
    gen.completion_tokens = 0;
    gen.drafter_diag = .off;
    gen.drafter_policy = Policy.initWithPriors(.{}, 7, .{ .plain_ms = 14.5, .step_ms = 2.5, .draft_ms = 3.0 });

    // Low acceptance holds at 5 instead of clamping down to 2 when short-draft clamp is disallowed.
    for (0..4) |_| gen.drafter_policy.observeGroupDraftOutcome(0, false, cost_res.allowShortDraftClamp(2));
    try std.testing.expectEqual(@as(usize, 5), Sched.slotMaxDrafts(&gen, 7, 64, 2, &cost_res));

    // A single 5-accept fluke stays at 5; a second consecutive 5-accept widens to 7.
    gen.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(2));
    try std.testing.expectEqual(@as(usize, 5), Sched.slotMaxDrafts(&gen, 7, 64, 2, &cost_res));
    gen.drafter_policy.observeGroupDraftOutcome(5, false, cost_res.allowShortDraftClamp(2));
    try std.testing.expectEqual(@as(usize, 7), Sched.slotMaxDrafts(&gen, 7, 64, 2, &cost_res));

    // Plain pruning drops the widened B=7 ladder back to 5 immediately.
    gen.drafter_policy.observeGroupPlainPrune();
    try std.testing.expectEqual(@as(usize, 5), Sched.slotMaxDrafts(&gen, 7, 64, 2, &cost_res));
}
