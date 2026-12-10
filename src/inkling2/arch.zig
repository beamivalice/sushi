//! Inkling-2 (`inkling2`) as the registry sees it: its one public face. The arch is registered, its config parses,
//! its chat face serves, and its forward runs on the GPU ops of `inkling2_forward_ops.zig` over the real trunk
//! (`inkling2_load.zig`) with the STQ experts of `inkling2_real.zig`. The decode state is MODULE-OWNED (one
//! `GpuState` per model, `ownsModuleDecodeState`), so the load serves one request at a time. The CPU oracle
//! (`inkling2_ref_*.zig`) is the reference the GPU forward is held to. See docs/inkling2-arch.md.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const trunk = @import("../trunk.zig");
const admission = @import("../arch/admission.zig");
const arch_config = @import("../arch/config.zig");
const registry = @import("../arch/registry.zig");
const model_weights = @import("../model_weights.zig");
const config_file = @import("inkling2_config.zig");
const inkling2_load = @import("inkling2_load.zig");
const inkling2_real = @import("inkling2_real.zig");
const forward_ops = @import("inkling2_forward_ops.zig");
const ref_model = @import("inkling2_ref_model.zig");
const Trunk = trunk.Trunk;
const Ops = mlx_ops.Ops;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const Model = *Trunk;

pub const packs = struct { // slot:packs
    pub const product = "Inkling-2";
    pub const published: bool = false;
    pub const aliases = [_]@import("../arch/packs.zig").Alias{};
};
pub const flags = @import("inkling2_flags.zig"); // slot:flags
pub const sched = @import("inkling2_sched.zig"); // slot:sched
pub const chat = @import("inkling2_chat.zig"); // slot:chat

pub const tools = struct {
    pub const @"inkling2-generate" = @import("inkling2_cli.zig");
};

// The slots below are empty until the forward lands: no drafter, no prefix codec, no own bill terms, text only.
pub const drafter = struct { // slot:drafter
    pub const kinds = [_]@import("../spec_kind.zig").Kind{};
};
pub const prefix = struct {}; // slot:prefix
pub const bill = struct {}; // slot:bill
pub const media = @import("inkling2_media.zig"); // slot:media

/// What `load.weights` keeps for `init`: the checkpoint directory and the STQ expert pack directory. The server
/// hands `model_dir` only to the arch's own load; the pack comes from `SUSHI_INKLING2_PACK`.
var saved_model_dir: ?[]const u8 = null;
var saved_pack_dir: ?[]const u8 = null;

pub const load = struct {
    /// The generic loader would read the whole checkpoint; Inkling-2 loads its own way in `init` (trunk from
    /// `model_dir`, experts from the pack), so this records the two directories and hands back empty weights.
    pub fn weights(
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        config: *const Config,
        load_vision: bool,
    ) !?model_weights.Weights {
        _ = .{ io, config, load_vision };
        const pack = std.mem.span(std.c.getenv("SUSHI_INKLING2_PACK") orelse return error.Inkling2PackMissing);
        saved_model_dir = try allocator.dupe(u8, model_dir);
        saved_pack_dir = try allocator.dupe(u8, pack);
        return model_weights.Weights.init(allocator);
    }

    /// What our own load keeps resident: the trunk that `inkling2_load.loadTrunk` reads from `model.llm.*` —
    /// embeddings, per-layer attention/KVQR/sconv/gate tensors, norms and the head, none of the routed experts
    /// (those stream from the STQ pack) — measured at ~16 GB for Inkling-2-Small, plus a ~3 GB margin for the
    /// one-layer expert cache the STQ streaming warms beside it. Inkling-2 has no MTP drafter, so `mtp_on`
    /// adds nothing.
    pub fn residentLoadBytes(
        io: std.Io,
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        config: *const Config,
        load_vision: bool,
        mtp_on: bool,
    ) !?u64 {
        _ = .{ io, allocator, model_dir, config, load_vision, mtp_on };
        const trunk_bytes: u64 = 16 << 30; // ~16 GB tronco medido (no-expertos de model.llm.*)
        const expert_cache_margin: u64 = 3 << 30; // ~3 GB cache de expertos de una capa
        return trunk_bytes + expert_cache_margin;
    }
};

pub const State = struct {
    cfg: ?config_file.Config = null,
    rcfg: ?ref_model.Config = null,
    trunk: ?inkling2_load.TrunkArrays = null,
    gw: ?forward_ops.GpuWeights = null,
    experts: ?*inkling2_real.StqExperts = null,
    gpu: ?forward_ops.GpuState = null,
    /// Every token fed to `gpu` since the request began (prompt and decode).
    fed: std.ArrayList(u32) = .empty,
    /// Leading tokens of this request that matched the snapshot and are not run yet (see `forward`).
    pending: usize = 0,
    /// The last prompt's state after its prefill, its tokens and its last logits: a request whose prompt starts with
    /// those tokens (the next turn of a conversation) restores it and prefills only what is new.
    snap: ?forward_ops.GpuState = null,
    snap_ids: std.ArrayList(u32) = .empty,
    snap_logits: ?mlx.mlx_array = null,

    /// The composed model, not the trunk's layers, runs every forward.
    pub fn runsOwnModel(self: *const State) bool {
        return self.gpu != null;
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        if (self.gpu) |*g| g.deinit(allocator);
        self.gpu = null;
        if (self.experts) |e| e.deinit();
        self.experts = null;
        if (self.gw) |gw| {
            gw.deinit(allocator);
            _ = mlx.mlx_array_free(gw.attn_queries);
        }
        self.gw = null;
        if (self.trunk) |*t| t.deinit(allocator);
        self.trunk = null;
        if (self.rcfg) |rc| allocator.free(rc.local);
        self.rcfg = null;
        self.cfg = null;
    }
};

pub const config_types = chat.config_types;
pub const discovery_types = config_types;
pub const config_facts: arch_config.Facts = .{
    .thinks_by_default = true,
};

pub const OwnConfig = config_file.Config;

pub fn parseConfig(config: *Config, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    const own = try config_file.parse(cfg_obj, root);
    config.model_type = if (own.loop_config != null) "inkling2_loop" else "inkling2";
    config.inkling2 = own;
}

pub fn releaseOwn() !OwnConfig {
    return config_file.parseText(chat.fixtures.config);
}

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    _ = .{ io, weights };
    var shell = try Trunk.initHost(allocator, config, s);
    errdefer shell.deinitTrunk();
    const st = &shell.arch_state.inkling2;
    errdefer st.deinit(allocator);
    const dir = saved_model_dir orelse return error.Inkling2ModelDirMissing;
    const pack = saved_pack_dir orelse return error.Inkling2PackMissing;
    const cfg = config.inkling2 orelse return error.Inkling2ConfigMissing;
    st.cfg = cfg;
    st.trunk = try inkling2_load.loadTrunk(allocator, s, dir, &cfg, null);
    st.rcfg = try inkling2_real.refConfig(cfg, allocator);
    st.gw = try inkling2_real.gpuWeightsFromTrunk(allocator, &st.trunk.?, cfg);
    st.experts = try inkling2_real.StqExperts.init(allocator, pack);
    st.gpu = try forward_ops.GpuState.initState(allocator, st.rcfg.?);
    return shell;
}

pub fn deinit(xfm: Model) void {
    dropSnap(xfm);
    const st = &xfm.arch_state.inkling2;
    st.fed.deinit(xfm.allocator);
    st.snap_ids.deinit(xfm.allocator);
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    const st = &xfm.arch_state.inkling2;
    if (st.gpu) |*g| g.deinit(xfm.allocator);
    st.gpu = try forward_ops.GpuState.initState(xfm.allocator, st.rcfg orelse return error.Inkling2StateMissing);
    return xfm.resetTrunk();
}

pub fn warmup(xfm: Model) !void {
    _ = xfm;
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    const st = &xfm.arch_state.inkling2;
    const rcfg = st.rcfg orelse return error.Inkling2StateMissing;
    if (st.gpu == null) return error.Inkling2StateMissing;
    const shape = mlx.getShape(ids);
    if (shape.len != 2 or shape[0] != 1) return error.InvalidShape;
    const n: usize = @intCast(shape[1]);
    // ids arrive as the `[1, T]` int32 array a forward takes; `step` reads host u32.
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, ids, .uint32, xfm.s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const host = (mlx.mlx_array_data_uint32(flat) orelse return error.InvalidShape)[0..n];
    // The decode state lives in the module (`ownsModuleDecodeState`), and nothing else tells it a new request began:
    // the slot's cache restarting at step 0 does. Without a fresh state there, every request appended to the last
    // one's history and the model read earlier conversations as its own context.
    if (ctx.cache.step == 0) {
        st.gpu.?.deinit(xfm.allocator);
        st.gpu = null;
        st.gpu = try forward_ops.GpuState.initState(xfm.allocator, rcfg);
        st.fed.clearRetainingCapacity();
        st.pending = 0;
    }
    if (ctx.cache.step != st.gpu.?.pos + st.pending) return error.Inkling2StateOutOfSync;
    defer ctx.cache.step += n;

    // Prefix cache: while the request's tokens repeat the last prompt's (`snap_ids`), nothing is computed (they are
    // `pending`); the snapshot is restored once the prompt reaches or passes its end. The server hands a long prompt
    // over in pieces, so a piece may end inside the snapshot: its logits are then the snapshot's, which a prefill's
    // caller does not read (it reads the last piece's last row). A prompt that leaves the snapshot midway replays
    // the pending tokens from nothing.
    var toks: []const u32 = host;
    var replay: ?[]u32 = null;
    defer if (replay) |r| xfm.allocator.free(r);
    const sn = st.snap_ids.items;
    if (st.snap != null and prefixCacheOn() and st.gpu.?.pos == 0 and sn.len > 0) {
        const rest = sn[st.pending..];
        if (n <= rest.len and std.mem.eql(u32, host, rest[0..n])) {
            try st.fed.appendSlice(xfm.allocator, host);
            st.pending += n;
            if (st.pending == sn.len) try restoreSnap(xfm);
            debugPrefix("ride", n, sn.len, st.pending);
            return try Ops.share(st.snap_logits.?);
        }
        if (n > rest.len and std.mem.eql(u32, host[0..rest.len], rest)) {
            try st.fed.appendSlice(xfm.allocator, rest);
            st.pending += rest.len;
            try restoreSnap(xfm);
            toks = host[rest.len..];
            debugPrefix("restore", n, sn.len, sn.len);
        } else if (st.pending > 0) {
            const r = try xfm.allocator.alloc(u32, st.pending + n);
            @memcpy(r[0..st.pending], st.fed.items[0..st.pending]);
            @memcpy(r[st.pending..], host);
            replay = r;
            toks = r;
            st.fed.clearRetainingCapacity();
            st.pending = 0;
            debugPrefix("replay", n, sn.len, r.len - n);
        }
    }
    const out = try runChunks(xfm, toks);
    try st.fed.appendSlice(xfm.allocator, toks);
    // Keep the state at the end of every prompt piece (more than one row, or a request's first forward).
    if (prefixCacheOn() and (n > 1 or ctx.cache.step == 0)) {
        saveSnap(xfm, out) catch dropSnap(xfm);
    }
    return out;
}

/// Runs `toks` through the decode state in chunks of `prefill_chunk` rows: one pass over T rows would build
/// [heads, T, T] attention scores and [T, vocab] logits at once (an agent's ~15k-token system prompt ran the GPU
/// out of memory). Each chunk is evaluated before the next, so its graph and scratch go; only the last chunk's
/// logits are returned, since a prefill's caller reads the last row.
fn runChunks(xfm: Model, toks: []const u32) !mlx.mlx_array {
    const st = &xfm.arch_state.inkling2;
    const rcfg = st.rcfg orelse return error.Inkling2StateMissing;
    const gw = st.gw orelse return error.Inkling2StateMissing;
    const experts = st.experts orelse return error.Inkling2StateMissing;
    const chunk = prefillChunk();
    var off: usize = 0;
    var last: ?mlx.mlx_array = null;
    errdefer if (last) |l| {
        _ = mlx.mlx_array_free(l);
    };
    while (off < toks.len) {
        const end = @min(toks.len, off + chunk);
        var o = Ops{ .s = xfm.s };
        defer o.deinit();
        const logits = try forward_ops.step(&o, xfm.allocator, rcfg, gw, &st.gpu.?, toks[off..end], .{ .stq = experts });
        defer _ = mlx.mlx_array_free(logits);
        const shp = mlx.getShape(logits);
        const three = try Ops.share(try o.reshape(logits, &.{ 1, shp[0], shp[1] }));
        if (end < toks.len) try mlx.check(mlx.mlx_array_eval(three));
        if (last) |l| _ = mlx.mlx_array_free(l);
        last = three;
        off = end;
    }
    return last orelse error.InvalidShape;
}

fn restoreSnap(xfm: Model) !void {
    const st = &xfm.arch_state.inkling2;
    const rcfg = st.rcfg orelse return error.Inkling2StateMissing;
    const fresh = try cloneState(xfm.allocator, rcfg, &st.snap.?);
    st.gpu.?.deinit(xfm.allocator);
    st.gpu = fresh;
    st.pending = 0;
}

fn debugPrefix(what: []const u8, n: usize, snap: usize, at: usize) void {
    if (std.c.getenv("SUSHI_INKLING2_PREFIX_DEBUG") == null) return;
    std.debug.print("[inkling2 prefix] {s} n={d} snap={d} at={d}\n", .{ what, n, snap, at });
}

fn prefixCacheOn() bool {
    const raw = std.c.getenv("SUSHI_INKLING2_PREFIX_CACHE") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

fn dropSnap(xfm: Model) void {
    const st = &xfm.arch_state.inkling2;
    if (st.snap) |*g| g.deinit(xfm.allocator);
    st.snap = null;
    if (st.snap_logits) |l| _ = mlx.mlx_array_free(l);
    st.snap_logits = null;
    st.snap_ids.clearRetainingCapacity();
}

/// Snapshot `gpu` (new handles on the same arrays: histories only ever grow past the rows a snapshot reads, and a
/// grown buffer is a new array), after evaluating it so no lazy node reads a buffer a later write changes.
fn saveSnap(xfm: Model, logits: mlx.mlx_array) !void {
    const st = &xfm.arch_state.inkling2;
    const rcfg = st.rcfg orelse return error.Inkling2StateMissing;
    try mlx.check(mlx.mlx_array_eval(logits));
    const g = &st.gpu.?;
    for ([_][]?mlx.mlx_array{ g.k_hist, g.v_hist, g.k_state, g.v_state, g.attn_state, g.mlp_state }) |list| {
        for (list) |opt| if (opt) |a| try mlx.check(mlx.mlx_array_eval(a));
    }
    dropSnap(xfm);
    st.snap = try cloneState(xfm.allocator, rcfg, g);
    st.snap_logits = try Ops.share(logits);
    try st.snap_ids.appendSlice(xfm.allocator, st.fed.items);
}

fn cloneState(allocator: std.mem.Allocator, rcfg: ref_model.Config, g: *const forward_ops.GpuState) !forward_ops.GpuState {
    var c = try forward_ops.GpuState.initState(allocator, rcfg);
    errdefer c.deinit(allocator);
    c.pos = g.pos;
    @memcpy(c.k_len, g.k_len);
    @memcpy(c.v_len, g.v_len);
    const src = [_][]?mlx.mlx_array{ g.k_hist, g.v_hist, g.k_state, g.v_state, g.attn_state, g.mlp_state };
    const dst = [_][]?mlx.mlx_array{ c.k_hist, c.v_hist, c.k_state, c.v_state, c.attn_state, c.mlp_state };
    for (src, dst) |s_list, d_list| {
        for (s_list, d_list) |opt, *d| {
            if (opt) |a| d.* = try Ops.share(a);
        }
    }
    return c;
}

/// Prefill chunk width (`SUSHI_INKLING2_PREFILL_CHUNK`, default 512 rows).
fn prefillChunk() usize {
    const raw = std.c.getenv("SUSHI_INKLING2_PREFILL_CHUNK") orelse return 512;
    const v = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return 512;
    return if (v >= 16) v else 512;
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    _ = .{ xfm, x };
    return error.DraftHeadUnsupported;
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    _ = xfm;
    return true;
}

pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    _ = config;
    return .{};
}

test "the release config parses as inkling2 and the registry dispatches it to inkling2" {
    const tag = registry.ofModelType("inkling2") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("inkling2", @tagName(tag));
    var config = try @import("../model_parse.zig").parseConfigFromJson(std.testing.allocator, chat.fixtures.config);
    defer config.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("inkling2", config.model_type);
    const own = config.inkling2 orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual((try releaseOwn()).hidden_size, own.hidden_size);
    try std.testing.expect(own.hidden_size > 0);
}

test "the Mini loop config parses as inkling2_loop and the registry dispatches it to inkling2" {
    const tag = registry.ofModelType("inkling2_loop") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("inkling2", @tagName(tag));
    var config = try @import("../model_parse.zig").parseConfigFromJson(std.testing.allocator, chat.fixtures.config_mini);
    defer config.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("inkling2_loop", config.model_type);
    const own = config.inkling2 orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2304), own.hidden_size);
    try std.testing.expect(own.loop_config != null);
}

test "the forward without a load refuses with its named error" {
    var xfm: Trunk = undefined;
    xfm.arch_state = .{};
    try std.testing.expectError(error.Inkling2StateMissing, forward(&xfm, undefined, undefined));
    try std.testing.expectError(error.DraftHeadUnsupported, lmHeadForDraft(&xfm, undefined));
}
