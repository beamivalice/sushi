//! Prefix-cache dispatch over the arch seam. The hot cache, the SSD tier and the SSM entries keep one code path;
//! what is an arch's own (its restore target, its per-entry rows, its disk sections) is declared by that arch's
//! `prefix` module and reached here, `inline else` over the enabled archs. Inference thread only.
//!
//! An arch's `prefix` module may declare, each optional:
//! - `Rows`: per-entry rows that scale with the prompt and ride beside the KV (deinit, bytes, rowBytes, len,
//!   trimmedCopy, share, releaseHandles; module fns `keepThrough`, `persistRows`);
//! - `State` (a pointer to the live request state), with `reset`, and the hooks `handover`, `rollbackLive`,
//!   `restoreDisk` and `restoreEntry`: a lookup restores into it instead of into SSM entries;
//! - `CacheState`: what the hot cache keeps per cache for this arch (default-initialised, `deinit(allocator)`);
//! - `diskLayoutKey(allocator, config, model_dir, xfm)`: the SSD namespace key when it names more than the config's tag;
//! - `checkpointsRequired(config)`, `adoptSpecHead`, `aux` (SSM entry accelerators), `disk` (the QSA-history section).
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const registry = @import("registry.zig");
const pc = @import("../prefix_cache.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("handle.zig");

const Tag = registry.Tag;
const tags = std.enums.values(Tag);

fn PT(comptime t: Tag) type {
    return registry.Mod(t).PrefixTypes;
}

fn pt(comptime t: Tag) PT(t) {
    return registry.Mod(t).prefix_traits;
}

fn P(comptime t: Tag) type {
    return registry.Mod(t).prefix;
}

const PayloadKind = enum { state, rows, cache_state };

fn Payload(comptime t: Tag, comptime which: PayloadKind) type {
    return switch (which) {
        .state => PT(t).State,
        .rows => PT(t).Rows,
        .cache_state => PT(t).CacheState,
    };
}

fn ByTag(comptime which: PayloadKind) type {
    var names: [tags.len][]const u8 = undefined;
    var types: [tags.len]type = undefined;
    for (tags, &names, &types) |t, *n, *ty| {
        n.* = @tagName(t);
        ty.* = Payload(t, which);
    }
    return @Union(.auto, Tag, &names, &types, &@splat(.{}));
}

fn isVoid(comptime T: type) bool {
    return T == void;
}

fn defaultOf(comptime T: type) *const anyopaque {
    const v: T = if (T == void) {} else .{};
    return &v;
}

fn firstWith(comptime name: []const u8) ?type {
    for (tags) |t| if (@hasDecl(P(t), name)) return @field(P(t), name);
    return null;
}

/// Whether the build carries this arch. An arch's own prefix code is compiled in every build that still imports its
/// folder, so it names its tag through the helpers below, which are unreachable where the arch is left out.
pub fn has(comptime name: []const u8) bool {
    return @hasField(Tag, name);
}

/// The restore target of an arch whose state is not SSM entries: one prong per enabled arch, void where it has none.
pub const State = ByTag(.state);

const RowsUnion = ByTag(.rows);

/// A lookup target holding the arch's state.
pub fn recurrent(comptime name: []const u8, state: anytype) pc.Recurrent {
    if (comptime !has(name)) unreachable;
    return .{ .arch = @unionInit(State, name, state) };
}

/// An entry's arch rows, whichever arch owns them.
pub const Rows = struct {
    v: RowsUnion,

    pub fn ofName(comptime name: []const u8, rows: anytype) Rows {
        if (comptime !has(name)) unreachable;
        return .{ .v = @unionInit(RowsUnion, name, rows) };
    }

    /// `as` by name, for the code of an arch the build may leave out.
    pub fn asName(self: anytype, comptime name: []const u8) @TypeOf(&@field(self.v, name)) {
        return &@field(self.v, name);
    }

    pub fn deinit(self: *Rows) void {
        switch (self.v) {
            inline else => |*r| if (comptime !isVoid(@TypeOf(r.*))) r.deinit(),
        }
    }

    pub fn len(self: *const Rows) usize {
        switch (self.v) {
            inline else => |r| if (comptime isVoid(@TypeOf(r))) unreachable else return r.len,
        }
    }

    pub fn bytes(self: *const Rows) u64 {
        switch (self.v) {
            inline else => |r| if (comptime isVoid(@TypeOf(r))) unreachable else return r.bytes(),
        }
    }

    pub fn rowBytes(self: *const Rows) u64 {
        switch (self.v) {
            inline else => |r| if (comptime isVoid(@TypeOf(r))) unreachable else return r.rowBytes(),
        }
    }

    pub fn releaseHandles(self: *Rows) void {
        switch (self.v) {
            inline else => |*r| if (comptime !isVoid(@TypeOf(r.*))) r.releaseHandles(),
        }
    }

    pub fn share(self: *const Rows) !Rows {
        switch (self.v) {
            inline else => |r, t| if (comptime isVoid(@TypeOf(r))) unreachable else return .{ .v = @unionInit(RowsUnion, @tagName(t), try r.share()) },
        }
    }

    pub fn trimmedCopy(self: *const Rows, n: usize, s: mlx.mlx_stream) !Rows {
        switch (self.v) {
            inline else => |r, t| if (comptime isVoid(@TypeOf(r))) unreachable else return .{ .v = @unionInit(RowsUnion, @tagName(t), try r.trimmedCopy(n, s)) },
        }
    }

    /// The checkpoints these rows can restore from: `cps` without those past the rows, the rest freed.
    pub fn keepCheckpoints(self: *const Rows, allocator: std.mem.Allocator, cps: []trunk.SSMCheckpoint) []trunk.SSMCheckpoint {
        switch (self.v) {
            inline else => |r, t| if (comptime isVoid(@TypeOf(r))) unreachable else return pt(t).keep_through.?(allocator, cps, r.len),
        }
    }

    /// The entry as the SSD tier stores it: the arch's own layout for these rows.
    pub fn persist(
        self: *const Rows,
        d: *kv_disk_cache.DiskTier,
        tokens: []const u32,
        has_tools: bool,
        media: pc.MediaStamp,
        cps: ?[]trunk.SSMCheckpoint,
        dflash: ?kv_disk_cache.SpecCommit,
        whole: bool,
        s: mlx.mlx_stream,
    ) !kv_disk_cache.PersistOutcome {
        switch (self.v) {
            inline else => |*r, t| if (comptime isVoid(@TypeOf(r.*))) unreachable else return pt(t).persist_rows.?(d, r, tokens, has_tools, media, cps, dflash, whole, s),
        }
    }
};

/// What the hot cache keeps per cache for each arch: a field per enabled arch, void where it keeps nothing.
pub const CacheState = blk: {
    var names: [tags.len][]const u8 = undefined;
    var types: [tags.len]type = undefined;
    var attrs: [tags.len]std.lang.Type.Struct.FieldAttributes = undefined;
    for (tags, &names, &types, &attrs) |t, *n, *ty, *a| {
        n.* = @tagName(t);
        ty.* = Payload(t, .cache_state);
        a.* = .{ .default_value_ptr = defaultOf(ty.*) };
    }
    break :blk @Struct(.auto, null, &names, &types, &attrs);
};

/// A record an arch keeps beside the cache's entries (a live state's): its tokens, readiness, tools flag, KV width,
/// and media boundary.
pub const LiveRecord = @import("traits.zig").LiveRecord;

/// The `i`th such record over every enabled arch; null past the last. An arch that keeps none has no `live_record`.
pub fn liveRecord(cs: *const CacheState, i: usize) ?LiveRecord {
    var at = i;
    inline for (tags) |t| {
        if (comptime !isVoid(Payload(t, .cache_state))) {
            if (comptime pt(t).live_record) |f| {
                var n: usize = 0;
                while (f(&@field(cs, @tagName(t)), n)) |r| : (n += 1) {
                    if (n == at) return r;
                }
                at -= n;
            }
        }
    }
    return null;
}

pub fn deinitCacheState(cs: *CacheState, allocator: std.mem.Allocator) void {
    inline for (tags) |t| {
        if (comptime !isVoid(Payload(t, .cache_state))) @field(cs, @tagName(t)).deinit(allocator);
    }
}

pub fn reset(s: State) void {
    switch (s) {
        inline else => |p, t| if (comptime isVoid(@TypeOf(p))) unreachable else pt(t).reset.?(p),
    }
}

/// Feeds the restored request state into a restore-tape digest; an arch without the hook adds nothing.
pub fn stateDigest(s: State, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) !void {
    switch (s) {
        inline else => |p, t| if (comptime isVoid(@TypeOf(p))) unreachable else if (comptime pt(t).state_digest) |f| try f(p, h, st),
    }
}

/// Feeds the in-checkpoint MTP head's restored state into a restore-tape digest; false when the arch keeps none.
pub fn headDigest(xfm: *trunk.Trunk, h: *std.crypto.hash.sha2.Sha256, st: mlx.mlx_stream) !bool {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| {
            const f = (comptime pt(t).head_digest) orelse return false;
            try f(m, h, st);
            return true;
        },
    }
}

/// A lookup may read the arch's state: an arch whose state is lent per request refuses one with none lent, before
/// anything is touched.
pub fn liveVariant(s: State) bool {
    switch (s) {
        inline else => |p, t| return if (comptime pt(t).live_variant) |f| f(p) else false,
    }
}

pub fn checkLent(s: State) !void {
    switch (s) {
        inline else => |p, t| if (comptime isVoid(@TypeOf(p))) unreachable else if (comptime pt(t).check_lent) |f| try f(p),
    }
}

/// The request's state is about to be replaced: what the arch keeps of the last one reaches SSD first.
pub fn handover(hc: *pc.HotPrefixCache, s: State, st: mlx.mlx_stream) void {
    switch (s) {
        inline else => |p, t| if (comptime isVoid(@TypeOf(p))) unreachable else if (comptime pt(t).handover) |f| f(hc, p, st),
    }
}

/// The live state rolled back in place instead of a stored restore; null when nothing live serves the prompt.
pub fn rollbackLive(
    hc: *pc.HotPrefixCache,
    s: State,
    target_cache: *trunk.KVCache,
    target_moe_seq_offset: *usize,
    st: mlx.mlx_stream,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    ram_match: ?pc.RamMatch,
) ?pc.LookupResult {
    switch (s) {
        inline else => |p, t| {
            if (comptime isVoid(@TypeOf(p))) unreachable;
            const f = (comptime pt(t).rollback_live) orelse return null;
            return f(hc, p, target_cache, target_moe_seq_offset, st, prompt_ids, has_tools, media_limits, ram_match);
        },
    }
}

/// The SSD arm for the arch's restore target. Null falls back to the cold path: an arch with a state never
/// restores through the dense chunks. `stepped`: an arch that reads a point in place (`plan_disk_restore`) plans the
/// restore and leaves it pending on `hc`; any other restores whole.
pub fn restoreDisk(
    hc: *pc.HotPrefixCache,
    d: *kv_disk_cache.DiskTier,
    s: State,
    target_cache: *trunk.KVCache,
    ram_eff: usize,
    prompt_ids: []const u32,
    has_tools: bool,
    media_limits: kv_disk_cache.MediaLimits,
    dflash_target: ?pc.DflashTarget,
    st: mlx.mlx_stream,
    stepped: bool,
) ?pc.LookupResult {
    switch (s) {
        inline else => |p, t| {
            if (comptime isVoid(@TypeOf(p))) unreachable;
            if (comptime pt(t).plan_disk_restore) |f| {
                if (stepped) return f(hc, d, p, target_cache, ram_eff, prompt_ids, has_tools, media_limits);
            }
            return pt(t).restore_disk.?(hc, d, p, target_cache, ram_eff, prompt_ids, has_tools, media_limits, dflash_target, st);
        },
    }
}

/// Installs the arch's state at the highest checkpoint of `e` at or below `restore_cap`; returns the position it
/// stands at, 0 when nothing could be installed.
pub fn restoreEntry(hc: *pc.HotPrefixCache, s: State, e: *pc.Entry, restore_cap: usize, prompt_ids: []const u32) !usize {
    switch (s) {
        inline else => |p, t| {
            if (comptime isVoid(@TypeOf(p))) unreachable;
            return pt(t).restore_entry.?(hc, p, e, restore_cap, prompt_ids);
        },
    }
}

/// Whether a config of this arch owns its own recurrent state (`State`), so RAM restores require checkpoints.
pub fn ownsState(config: *const model.ModelConfig) bool {
    const tag = registry.ofModelType(config.model_type) orelse return false;
    switch (tag) {
        inline else => |t| return comptime !isVoid(Payload(t, .state)),
    }
}

/// Whether a config of this arch restores only from checkpoints, so the cache is off without them.
pub fn checkpointsRequired(config: *const model.ModelConfig) bool {
    const tag = registry.ofModelType(config.model_type) orelse return false;
    switch (tag) {
        inline else => |t| return if (comptime registry.Mod(t).billing_traits.checkpoints_required) |f| f(config) else false,
    }
}

/// Whether the loaded model's whole request state is checkpointed as restore points rather than SSM entries, and its
/// prefill reads the next chunk's rows ahead.
pub fn restorePointModel(xfm: *trunk.Trunk) bool {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| return if (comptime pt(t).restore_point_model) |f| f(m) else false,
    }
}

/// How a loaded model's RAM prefix tier holds reusable state:
/// `.snapshots` = detached copies inside `HotPrefixCache.entries`;
/// `.seats` = live per-seat request state parked in-place (served Hy4-Flash / Step-5).
pub const RamBacking = @import("traits.zig").RamBacking;

/// How `xfm`'s RAM prefix tier stores reusable state.
pub fn ramBacking(xfm: *trunk.Trunk) RamBacking {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| return if (comptime pt(t).ram_backing) |f| f(m) else .snapshots,
    }
}

/// Resident bytes held by parked seat `seat_idx` on a `.seats`-backed model; null if the seat is
/// empty, currently held by an active request, or the arch has no seated backing.
pub fn parkedSeatBytes(xfm: *trunk.Trunk, seat_idx: usize) ?u64 {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| return if (comptime pt(t).parked_seat_bytes) |f| f(m, seat_idx) else null,
    }
}

/// A prefill checkpoint of a restore-point model at `pos`; `to_ssd` says a write-through takes it before the next
/// forward, so the arch may share its rows. Null for a model that checkpoints by other means.
pub fn captureCheckpoint(allocator: std.mem.Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, to_ssd: bool) !?trunk.SSMCheckpoint {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| return if (comptime pt(t).capture_checkpoint) |f| try f(allocator, m, ctx, pos, to_ssd) else null,
    }
}

/// The rows each layer's own row stores hold now, into the chunk's room (`trunk.Room.rows`); untouched where the arch
/// keeps none beside its KV cache.
pub fn rowCaps(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, into: *@FieldType(trunk.Room, "rows")) !void {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime pt(t).row_caps) |f| try f(m, ctx, into),
    }
}

/// The request's last row, bound to the arch's own row stores before its first forward (`kv_cache.Hold.end`): they are
/// made that long now, as the KV cache is made its reservation. No-op where the arch keeps none.
pub fn bindRows(xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, end: usize) !void {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| if (comptime pt(t).bind_rows) |f| try f(m, ctx, end),
    }
}

/// Checkpoints one RAM entry or one prefill keeps in memory, when the arch caps them below the launch value `global`.
pub fn checkpointMax(config: *const model.ModelConfig, global: u32) u32 {
    const tag = registry.ofModelType(config.model_type) orelse return global;
    switch (tag) {
        inline else => |t| return if (comptime pt(t).checkpoint_max) |f| f(global) else global,
    }
}

/// Checkpoints one RAM entry keeps across commits: the arch's entry cap, else `checkpointMax`.
pub fn entryCheckpointMax(config: *const model.ModelConfig, global: u32) u32 {
    const tag = registry.ofModelType(config.model_type) orelse return global;
    switch (tag) {
        inline else => |t| return if (comptime pt(t).entry_checkpoint_max) |f| f(global) else checkpointMax(config, global),
    }
}

pub const LeanPoints = *const fn ([]trunk.SSMCheckpoint) void;

/// How the arch shares an entry's growing rows between its checkpoints, null when each holds its own.
pub fn leanPoints(config: *const model.ModelConfig) ?LeanPoints {
    const tag = registry.ofModelType(config.model_type) orelse return null;
    switch (tag) {
        inline else => |t| return pt(t).lean_points,
    }
}

/// The most restore points one SSD entry keeps, when the arch states a cap.
pub fn diskCheckpointCap(config: *const model.ModelConfig) ?u32 {
    const tag = registry.ofModelType(config.model_type) orelse return null;
    switch (tag) {
        inline else => |t| return pt(t).disk_checkpoint_cap,
    }
}

/// The stream a prefix cache's arrays live on: a Cooler load's side (`cooler_side`), null for MLX's.
pub const arraysOn = @import("../cooler_side.zig").stream;

/// The arch keeps its off-grid restore points (a prompt end, a reply end) in RAM under SSD-first, writing them only
/// when they would be lost or no newer point extends them (docs/engine-prefix-cache.md#held-points).
pub fn holdsOffGridPoints(config: *const model.ModelConfig) bool {
    const tag = registry.ofModelType(config.model_type) orelse return false;
    return switch (tag) {
        inline else => |t| registry.Mod(t).billing_traits.holds_off_grid_points,
    };
}

/// Tells the SSD tier how the arch's restore points split into rows that grow with the prompt and fixed arrays.
pub fn setDiskGrownSpec(allocator: std.mem.Allocator, config: *const model.ModelConfig, tier: *kv_disk_cache.DiskTier) !void {
    const tag = registry.ofModelType(config.model_type) orelse return;
    switch (tag) {
        inline else => |t| if (comptime pt(t).set_disk_grown_spec) |f| try f(allocator, config, tier),
    }
}

/// Snapshots a request's SSD KV-offload pages into `<tier.root>/kvp/e<entry_id>.kvp` + `.kvi` and
/// registers the sidecar with `DiskTier.adoptSealedKvp`. No-op for archs without `commitKvOffloadSidecar`.
pub fn commitKvOffloadSidecar(
    handle: arch_state.Handle,
    cache: *trunk.KVCache,
    mtp_cache: ?*const trunk.KVCache,
    mtp_pos: usize,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    limit_pos: usize,
    s: mlx.mlx_stream,
) void {
    const xfm = arch_state.trunk(handle);
    const tag = registry.ofModelType(xfm.config.model_type) orelse return;
    switch (tag) {
        inline else => |t| if (comptime @hasDecl(P(t), "commitKvOffloadSidecar")) {
            P(t).commitKvOffloadSidecar(xfm, cache, mtp_cache, mtp_pos, tier, entry_id, limit_pos, s);
        },
    }
}

/// Restores a sealed `<tier.root>/kvp/e<entry_id>.kvp` sidecar into a freshly bound offload slot.
/// Returns `true` if restored, `false` if this arch has no KV-offload sidecar hook.
pub fn restoreKvOffloadSidecar(
    handle: arch_state.Handle,
    cache: *trunk.KVCache,
    ssm_entries: ?[]trunk.SSMCacheEntry,
    mtp_cache: ?*trunk.KVCache,
    tier: *kv_disk_cache.DiskTier,
    entry_id: u64,
    restored_tokens: usize,
    mtp_tokens: usize,
    s: mlx.mlx_stream,
) !bool {
    const xfm = arch_state.trunk(handle);
    const tag = registry.ofModelType(xfm.config.model_type) orelse return false;
    return switch (tag) {
        inline else => |t| if (comptime @hasDecl(P(t), "restoreKvOffloadSidecar"))
            try P(t).restoreKvOffloadSidecar(xfm, cache, ssm_entries, mtp_cache, tier, entry_id, restored_tokens, mtp_tokens, s)
        else
            false,
    };
}

/// Prefix-cache policy resolved once from an arch's compile-time facts and prefix hooks (`model_load.attachPrefixCache`).
pub const Traits = struct {
    disk_cp_thin: trunk.ThinPolicy,
    ram_cp_thin: trunk.ThinPolicy,
    disk_ssm_max_per_entry: u32,
    qsa_history_required: bool,
    holds_off_grid_points: bool,
};

pub fn traits(config: *const model.ModelConfig, ram_enabled: bool) Traits {
    assertContracts();
    const arch_config = @import("config.zig");
    const state_beside_kv = arch_config.fact(config, "state_beside_kv");
    const long_ctx = config.longCtxGated();
    return .{
        .disk_cp_thin = if (long_ctx or !ram_enabled or state_beside_kv) .min_span_recency else .oldest,
        .ram_cp_thin = if (long_ctx or state_beside_kv) .min_span_recency else .min_span,
        .disk_ssm_max_per_entry = if (diskCheckpointCap(config)) |cap|
            cap
        else if (arch_config.fact(config, "kda_state") or long_ctx or !ram_enabled)
            kv_disk_cache.SSM_DISK_MAX_PER_ENTRY
        else
            kv_disk_cache.SSM_DISK_MAX_PER_ENTRY_LEGACY,
        .qsa_history_required = config.indexer_budget != 0 and !arch_config.fact(config, "latent_kv"),
        .holds_off_grid_points = holdsOffGridPoints(config),
    };
}

/// Compile-time check of every enabled arch's `prefix_traits` contract. Called from GPU-tier entrypoints
/// (`traits`, `registry_test`) rather than a top-level `comptime` block so MLX-free host-tier tests that
/// only inspect `CacheState` or `checkpointsRequired` do not materialize GPU prefix hooks.
pub fn assertContracts() void {
    comptime {
        const arch_config = @import("config.zig");
        for (tags) |t| {
            const Mod = registry.Mod(t);
            const pref = pt(t);
            const owns_state = !isVoid(Payload(t, .state));
            const owns_rows = !isVoid(Payload(t, .rows));
            const has_grown_spec = pref.set_disk_grown_spec != null;
            const facts = if (@hasDecl(Mod, "config_facts")) Mod.config_facts else arch_config.Facts{};

            if (owns_state) {
                if (pref.reset == null) @compileError(@tagName(t) ++ " declares prefix_traits State without reset");
                if (pref.restore_disk == null) @compileError(@tagName(t) ++ " declares prefix_traits State without restore_disk");
                if (pref.restore_entry == null) @compileError(@tagName(t) ++ " declares prefix_traits State without restore_entry");
                if (pref.state_digest == null) @compileError(@tagName(t) ++ " declares prefix_traits State without state_digest");
            }
            if (owns_rows) {
                if (pref.keep_through == null) @compileError(@tagName(t) ++ " declares prefix_traits Rows without keep_through");
                if (pref.persist_rows == null) @compileError(@tagName(t) ++ " declares prefix_traits Rows without persist_rows");
            }
            // Every arch with grown-row restore points (`State` + `set_disk_grown_spec`) keeps its state beside KVCache
            // and needs a >= 64 SSD checkpoint cap for 8192-token grids out to 1M context.
            if (owns_state and has_grown_spec) {
                if (!facts.state_beside_kv)
                    @compileError(@tagName(t) ++ " declares State + set_disk_grown_spec without config_facts.state_beside_kv = true");
                if (pref.disk_checkpoint_cap == null or pref.disk_checkpoint_cap.? < 64)
                    @compileError(@tagName(t) ++ " declares State + set_disk_grown_spec without prefix_traits.disk_checkpoint_cap >= 64");
            }
            // Any arch declaring custom `ram_backing` must be SSD-first capable or long-context gated.
            if (pref.ram_backing != null) {
                if (!(facts.ssd_first_capable or facts.long_ctx_gated))
                    @compileError(@tagName(t) ++ " declares prefix_traits.ram_backing without ssd_first_capable or long_ctx_gated");
            }
        }
    }
}

/// The forward context's request when its arch's prefill chunks and checkpoints by it; null otherwise (an arch whose
/// restore points come from its model, `captureCheckpoint`, keeps its request out of the prefill loop).
pub fn prefillRequest(ctx: *const trunk.ForwardCtx) ?arch_state.RequestRef {
    const request = arch_state.requestOf(ctx) orelse return null;
    switch (request.arch()) {
        inline else => |t| return if (comptime pt(t).capture_request != null) request else null,
    }
}

/// A prefill checkpoint of the request at absolute `pos`.
pub fn captureRequest(allocator: std.mem.Allocator, request: arch_state.RequestRef, pos: usize, s: mlx.mlx_stream) !trunk.SSMCheckpoint {
    if (comptime arch_state.request_archs.len == 0) unreachable;
    switch (request.member) {
        inline else => |r, m| {
            const t = @field(Tag, @tagName(m));
            const f = (comptime pt(t).capture_request) orelse unreachable;
            return f(allocator, r, pos, s);
        },
    }
}

/// Whether a checkpoint may be kept at `pos`: any position without a request, the arch's own boundaries with one.
pub fn restorableCheckpoint(request: ?arch_state.RequestRef, pos: usize) bool {
    const r = request orelse return true;
    switch (r.arch()) {
        inline else => |t| return if (comptime pt(t).restorable_at) |f| f(pos) else true,
    }
}

/// The absolute-position grid a request's prefill chunks on, when the request's arch overrides the launch stride.
pub fn requestCheckpointStride(request: arch_state.RequestRef) ?usize {
    switch (request.arch()) {
        inline else => |t| {
            if (comptime pt(t).request_checkpoint_stride) |f| return f();
        },
    }
    return null;
}

/// The grid its checkpoints are kept on, when the request's arch overrides the chunk stride.
pub fn requestCaptureStride(request: arch_state.RequestRef) ?usize {
    switch (request.arch()) {
        inline else => |t| {
            if (comptime pt(t).request_capture_stride) |f| return f();
        },
    }
    return null;
}

/// Tail tokens the chunk loop holds back for the final checkpoint, for a prompt of `prompt_len` starting at `offset`,
/// as the request's own arch counts them.
pub fn requestCaptureBackoff(request: arch_state.RequestRef, cap: u32, offset: usize, prompt_len: usize) usize {
    switch (request.arch()) {
        inline else => |t| {
            if (comptime pt(t).request_capture_backoff) |f| return f(cap, offset, prompt_len);
        },
    }
    @panic("no arch keeps a slot request");
}

/// The end of the next prefill chunk, when the request's arch overrides the default chunk grid walk.
pub fn requestChunkEnd(request: arch_state.RequestRef, pos: usize, prefix_len: usize, default_chunk: usize, grid: usize, offset: usize, adaptive_width: bool) ?usize {
    switch (request.arch()) {
        inline else => |t| {
            if (comptime pt(t).request_chunk_end) |f| return f(pos, prefix_len, default_chunk, grid, offset, adaptive_width);
        },
    }
    return null;
}

/// The stored-state layout the SSD namespace is keyed by, when the loaded arch names more than the config's own tag.
pub fn diskLayoutKey(allocator: std.mem.Allocator, config: *const model.ModelConfig, model_dir: []const u8, xfm: *trunk.Trunk) !?[]u8 {
    switch (registry.handleOf(xfm)) {
        inline else => |_, t| return if (comptime pt(t).disk_layout_key) |f| f(allocator, config, model_dir, xfm) else null,
    }
}

/// A committed MTP head's snapshot adopted into the loaded model's own head, as `plan` decided. Null leaves the head
/// blind: an arch with no in-checkpoint head declines every snapshot.
pub fn adoptSpecHead(xfm: *trunk.Trunk, plan: pc.SpecAdopt, snap: *const pc.DflashSnap, base_pos: *usize) ?usize {
    switch (registry.handleOf(xfm)) {
        inline else => |m, t| return if (comptime pt(t).adopt_spec_head) |f| f(m, plan, snap, base_pos) else null,
    }
}

/// SSM entry accelerators (the QSA history buffers, the GDN replay) belong to the arch that carries that state.
pub const aux = firstWith("aux") orelse struct {
    const mlx_pages = @import("../mlx_pages.zig");
    pub const QSA_RING_ROWS: c_int = 32;
    pub const QSA_MAX_COMPRESS_RATIO: c_int = 8;
    pub const QSA_HEAD_MARKS_MAX: usize = 0;
    pub const QsaHeadMark = struct {
        pos: c_int = 0,
        rows: mlx.mlx_array = .{ .ctx = null },
    };
    pub const QsaHeadMarkSet = struct {
        pub fn slice(_: *const @This()) []const QsaHeadMark {
            return &.{};
        }
        pub fn share(_: []const QsaHeadMark) @This() {
            return .{};
        }
        pub fn deinit(_: *@This()) void {}
        pub fn bytes(_: *const @This()) u64 {
            return 0;
        }
        pub fn put(_: *@This(), _: c_int, rows: mlx.mlx_array) void {
            if (rows.ctx != null) _ = mlx.mlx_array_free(rows);
        }
    };
    pub const ssm_hooks: ?*const ssm_cache.AuxHooks = null;
    pub const VerifyQsaSaved = struct {};
    pub fn verifyQsaCapture(_: std.mem.Allocator, _: *const ssm_cache.SSMCacheEntry, _: *ssm_cache.SSMCacheEntrySnapshot, _: mlx.mlx_stream) !VerifyQsaSaved {
        return .{};
    }
    pub fn verifyQsaRestore(_: *ssm_cache.SSMCacheEntry, _: *VerifyQsaSaved, _: mlx.mlx_stream) void {}
    pub fn verifyQsaDeinit(_: *VerifyQsaSaved) void {}
    pub fn clearQsaReservation(_: *ssm_cache.SSMCacheEntry) void {}
    pub fn keptPooledBlocks(keep_rows: c_int, ratio: c_int) c_int {
        return @divTrunc(keep_rows, ratio);
    }
    pub fn truncatePooled(_: *mlx.mlx_array, _: c_int, _: c_int, _: mlx.mlx_stream, _: bool) !void {}
    pub fn seedCapBuf(_: mlx.mlx_stream, _: mlx.mlx_array, _: usize, _: usize) !mlx_pages.InPlace {
        return .none;
    }
    pub fn capBufAppend(_: mlx.mlx_stream, _: *mlx_pages.InPlace, _: *mlx.mlx_array, _: *c_int, _: mlx.mlx_array, _: usize, _: trunk.Hold, _: usize) !void {}
    pub fn qsaHistoryRows(_: *const ssm_cache.SSMCacheEntry) c_int {
        return 0;
    }
    pub fn qsaRawKeyBytes(_: *const ssm_cache.SSMCacheEntry) u64 {
        return 0;
    }
    pub fn ssmAuxIsQsaHistory(_: *const ssm_cache.SSMCacheEntry) bool {
        return false;
    }
    pub fn ssmFreeQsaState(_: *ssm_cache.SSMCacheEntry) void {}
    pub fn qsaKeyAppendPlan(rows: usize, cap: usize, add: usize, _: trunk.Hold, _: usize) struct { new_cap: usize, write_at: usize, new_rows: usize } {
        return .{ .new_cap = @max(cap, rows + add), .write_at = rows, .new_rows = rows + add };
    }
    pub fn qsaPooledCapacity(_: ?[]const ssm_cache.SSMCacheEntry) usize {
        return 0;
    }
    pub fn qsaLeftoverAt(_: mlx.mlx_array, _: c_int, _: c_int, _: c_int, _: mlx.mlx_stream) !mlx.mlx_array {
        return .{ .ctx = null };
    }
    pub fn qsaResliceToKeep(_: *ssm_cache.SSMCacheEntry, _: c_int, _: mlx.mlx_stream) !bool {
        return false;
    }
    pub fn applyQsaHistoryAt(_: []ssm_cache.SSMCacheEntry, _: *const ssm_cache.SSMCheckpoint, _: usize, _: mlx.mlx_stream, _: bool) !void {}
    pub fn attachQsaHistoryToLatest(_: []ssm_cache.SSMCheckpoint, _: []const ssm_cache.SSMCacheEntry, _: mlx.mlx_stream) !void {}
    pub fn handoffQsaHistoryToLatest(_: []ssm_cache.SSMCheckpoint, _: []const ssm_cache.SSMCacheEntry, _: mlx.mlx_stream) !void {}
    pub fn lendQsaHistoryToLatest(_: []ssm_cache.SSMCheckpoint, _: []const ssm_cache.SSMCacheEntry, _: mlx.mlx_stream) !void {}
    pub fn commitQsaHistoryToLatest(_: []ssm_cache.SSMCheckpoint, _: []const ssm_cache.SSMCacheEntry, _: mlx.mlx_stream) !void {}
    pub fn sliceQsaHistoryOntoCheckpoint(_: *ssm_cache.SSMCheckpoint, _: *const ssm_cache.SSMCheckpoint, _: usize, _: mlx.mlx_stream) !void {}
    pub fn keepOnlyLatestQsaHistory(_: []ssm_cache.SSMCheckpoint) void {}
    pub fn dropQsaHistory(_: *ssm_cache.SSMCheckpoint) void {}
    pub fn reserveQsaHistoryWithHead(_: ?[]ssm_cache.SSMCacheEntry, _: ?*ssm_cache.SSMCacheEntry, _: trunk.Hold) void {}
    pub fn growQsaHistoryAhead(_: ?[]ssm_cache.SSMCacheEntry, _: usize, _: mlx.mlx_stream) !void {}
    pub fn checkpointHasQsaPooled(_: *const ssm_cache.SSMCheckpoint) bool {
        return false;
    }
    pub fn checkpointListHasQsaPooled(_: []const ssm_cache.SSMCheckpoint) bool {
        return false;
    }
    pub fn checkpointQsaCoversPos(_: *const ssm_cache.SSMCheckpoint, _: *const ssm_cache.SSMCheckpoint, _: usize) bool {
        return true;
    }
    pub fn entriesHaveQsaHistory(_: []const ssm_cache.SSMCacheEntry) bool {
        return false;
    }
    pub fn qsaRestoreSatisfiesForward(_: []const ssm_cache.SSMCacheEntry, _: usize) bool {
        return true;
    }
    pub fn snapshotHasQsaHistory(_: *const ssm_cache.SSMCacheEntrySnapshot) bool {
        return false;
    }
    pub fn snapshotHasLoopExtraKv(_: *const ssm_cache.SSMCacheEntrySnapshot) bool {
        return false;
    }
    pub fn slicedLoopExtraKvBytes(_: *const ssm_cache.SSMCacheEntrySnapshot, _: usize, _: usize) u64 {
        return 0;
    }
};

/// The QSA-history section of an SSD record: the same arch's, with the sidecar file it writes.
pub const disk = firstWith("disk") orelse struct {
    const DiskTier = kv_disk_cache.DiskTier;
    pub fn qsaHistoryRowsOf(_: *const trunk.SSMCheckpoint) c_int {
        return 0;
    }
    pub fn newestQsaCheckpoint(_: []const trunk.SSMCheckpoint) ?*const trunk.SSMCheckpoint {
        return null;
    }
    pub fn writeQsaHistoryFile(_: *DiskTier, _: []const u8, _: *const trunk.SSMCheckpoint, _: mlx.mlx_stream) !u64 {
        return 0;
    }
    pub fn loadQsaHistoryFile(_: *DiskTier, _: u64, _: usize) !trunk.SSMCheckpoint {
        return error.DiskCacheNoCheckpoint;
    }
    pub fn persistQsaHistory(
        _: *DiskTier,
        _: []const u8,
        _: ?[]const trunk.SSMCheckpoint,
        inherited: bool,
        inherited_rows: u32,
        held_bytes: u64,
        held_has_pooled: bool,
        _: u32,
        _: mlx.mlx_stream,
        _: DiskTier.SegPrev,
    ) !DiskTier.QsaHistoryResult {
        return .{ .inherited = inherited, .rows = inherited_rows, .bytes = if (inherited) 0 else held_bytes, .has_pooled = held_has_pooled };
    }
    pub fn linkInheritedQsa(_: *DiskTier, _: DiskTier.ChunkDonor, _: u64) bool {
        return false;
    }
};

test "the dispatch unions have one prong per enabled arch, in registry order" {
    inline for (.{ State, RowsUnion }) |U| {
        const names = @typeInfo(U).@"union".field_names;
        try std.testing.expectEqual(tags.len, names.len);
        inline for (names, tags) |name, t| try std.testing.expectEqualStrings(@tagName(t), name);
    }
    const names = @typeInfo(CacheState).@"struct".field_names;
    try std.testing.expectEqual(tags.len, names.len);
    inline for (names, tags) |name, t| try std.testing.expectEqualStrings(@tagName(t), name);
}

test "every enabled arch has a prefix_traits contract, and only the archs with the state declare it" {
    inline for (tags) |t| {
        const pref = pt(t);
        const owns_rows = comptime !isVoid(Payload(t, .rows));
        const owns_state = comptime !isVoid(Payload(t, .state));
        try std.testing.expectEqual(owns_rows, comptime @hasDecl(P(t), "Rows"));
        try std.testing.expectEqual(owns_state, comptime @hasDecl(P(t), "State"));
        if (owns_state) {
            try std.testing.expect(pref.reset != null and pref.restore_disk != null and pref.restore_entry != null);
        }
        if (owns_rows) {
            try std.testing.expect(pref.keep_through != null and pref.persist_rows != null);
        }
    }
}

test "only an arch whose request state is a checkpoint requires checkpoints" {
    const rows = [_]struct { model_type: []const u8, want: bool }{
        .{ .model_type = "deepseek_v41", .want = true },
        .{ .model_type = "glm5_next", .want = false },
        .{ .model_type = "qwen4_exp", .want = false },
        .{ .model_type = "mimo_v2", .want = false },
        .{ .model_type = "mistral", .want = false },
    };
    for (rows) |r| {
        if (registry.ofModelType(r.model_type) == null and model.isServedArch(r.model_type)) continue;
        var config = model.ModelConfig{ .model_type = r.model_type };
        try std.testing.expectEqual(r.want, checkpointsRequired(&config));
    }
}
