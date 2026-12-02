//! What a model and a forward carry for their arch beside the trunk. `Trunk.arch_state` has a field per enabled arch,
//! the `State` its `arch.zig` declares; `ForwardCtx.arch_ctx` the same over `Ctx`. An arch that declares neither has
//! a void field, and every field is default-initialised, so a context built by hand carries each arch's empty state.
//!
//! A `State` may declare `init` (filled after the trunk's weights, from `InitArgs`), `ctx(*State) Ctx` (what the
//! default context carries), `runsOwnModel` (its own model, not the trunk's layers, runs the forward), `sharesReadonly`
//! (weights every slot reads), `specRollsBack`, `rawEmbedding`, `headShortlist` (an argmax-only readout of the lm
//! head), `clearCompiled` (closures bound to the compiling thread) and the trunk ops below that take the trunk. A `Ctx`
//! with a `request` field points at the request a slot owns beside its KV cache (`SlotRequest`); one may declare
//! `mrope`/`setMrope` (an M-RoPE position table) and `logMeters` (per-request meters).
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const mrope = @import("../mrope.zig");
const mtp = @import("../mtp.zig");
const registry = @import("registry.zig");
const arch_config = @import("config.zig");
const trunk = @import("../trunk.zig");
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;

const tags = std.enums.values(registry.Tag);

fn Decl(comptime t: registry.Tag, comptime name: []const u8) type {
    return if (@hasDecl(registry.Mod(t), name)) @field(registry.Mod(t), name) else void;
}

fn defaultOf(comptime T: type) *const anyopaque {
    const v: T = if (T == void) {} else .{};
    return &v;
}

fn PerArch(comptime name: []const u8) type {
    var names: [tags.len][]const u8 = undefined;
    var types: [tags.len]type = undefined;
    var attrs: [tags.len]std.lang.Type.Struct.FieldAttributes = undefined;
    for (tags, &names, &types, &attrs) |t, *n, *ty, *a| {
        n.* = @tagName(t);
        ty.* = Decl(t, name);
        a.* = .{ .default_value_ptr = defaultOf(ty.*) };
    }
    return @Struct(.auto, null, &names, &types, &attrs);
}

/// `Trunk.arch_state`: each enabled arch's model-lifetime state.
pub const State = PerArch("State");
/// `ForwardCtx.arch_ctx`: each enabled arch's per-forward context.
pub const Ctx = PerArch("Ctx");

fn has(comptime T: type, comptime name: []const u8) bool {
    return T != void and @hasDecl(T, name);
}

/// The context a model's own state gives a forward that no slot supplies.
pub fn ctxOf(s: *State) Ctx {
    var out: Ctx = .{};
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "ctx")) @field(out, @tagName(t)) = @field(s, @tagName(t)).ctx();
    }
    return out;
}

pub fn runsOwnModel(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "runsOwnModel")) if (@field(s, @tagName(t)).runsOwnModel()) return true;
    }
    return false;
}

/// A load's served warm (`cooler_warm.warmServed`) runs from here to `servedWarmEnd`: its requests carry no slot and
/// pass no admission, so an arch that caps a request's forwards by its bill opens its warm budget, and one that keeps a
/// state per request lends its own (`State.servedWarmBegin`).
pub fn servedWarmBegin(s: *State) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "servedWarmBegin")) @field(s, @tagName(t)).servedWarmBegin();
    }
}

pub fn servedWarmEnd(s: *State) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "servedWarmEnd")) @field(s, @tagName(t)).servedWarmEnd();
    }
}

pub fn sharesReadonly(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "sharesReadonly")) if (@field(s, @tagName(t)).sharesReadonly()) return true;
    }
    return false;
}

/// Frees the arch's compiled closures, bound to the thread that compiled them.
pub fn clearCompiled(s: *State) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "clearCompiled")) @field(s, @tagName(t)).clearCompiled();
    }
}

/// Which of an arch's kernels a load compiles: a server compiles every one, the offline tools the decode-state gates.
pub const CompileSet = enum { gates, all };

/// The trunk ops below are functions a `State` declares over the trunk. Each built arch's runs on every trunk, and one
/// whose state on `t` is empty finds nothing to do.
fn trunkHook(comptime name: []const u8, args: anytype) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), name)) @call(.auto, @field(Decl(t, "State"), name), args);
    }
}

fn trunkHookTry(comptime name: []const u8, args: anytype) !void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), name)) try @call(.auto, @field(Decl(t, "State"), name), args);
    }
}

pub fn compile(t: *Trunk, set: CompileSet) void {
    trunkHook("compile", .{ t, set });
}

/// The arch's MTP head takes the trunk's KV scheme.
pub fn applyHeadKvQuant(t: *Trunk, kv: trunk.KVQuantConfig) !void {
    try trunkHookTry("applyHeadKvQuant", .{ t, kv });
}

/// Builds the MTP head's draft rerank; whether one is built.
pub fn buildDraftRerank(t: *Trunk) !bool {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime has(S, "buildDraftRerank")) if (try S.buildDraftRerank(t)) return true;
    }
    return false;
}

/// The MTP head's coarse-rerank shortlists for a group's stacked draft rows; false when the head built no rerank.
pub fn draftShortlists(t: *Trunk, x: mlx.mlx_array, suppress: ?mlx.mlx_array, out: []mtp.Shortlist) !bool {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime has(S, "draftShortlists")) return S.draftShortlists(t, x, suppress, out);
    }
    return error.NoMtpHead;
}

/// A checkpoint is taken at `row` of the MTP head's own rows.
pub fn markHeadCheckpoint(t: *Trunk, row: usize) !void {
    try trunkHookTry("markHeadCheckpoint", .{ t, row });
}

/// `markHeadCheckpoint`, logging the arch's own line when it fails.
pub fn markHeadCheckpointLogged(t: *Trunk, row: usize) void {
    markHeadCheckpoint(t, row) catch |e| trunkHook("logHeadCheckpointFailure", .{e});
}

/// The per-model tables a forward builds from its slot's positions are stale: another slot runs next.
pub fn markTablesStale(t: *Trunk) void {
    trunkHook("markTablesStale", .{t});
}

/// Frees the per-model position tables.
pub fn resetTables(t: *Trunk) void {
    trunkHook("resetTables", .{t});
}

/// The slot's state leaves the batched decode group before a forward of its own.
pub fn releaseGroup(t: *Trunk, ctx: *ForwardCtx) !void {
    try trunkHookTry("releaseGroup", .{ t, ctx });
}

/// The slot whose `entries` these are leaves the batched decode group for good.
pub fn dropGroup(t: *Trunk, entries: []trunk.SSMCacheEntry) !void {
    try trunkHookTry("dropGroup", .{ t, entries });
}

/// Fills what a forward over lazy ids left for the host (`ForwardCtx.lazy_ids`), syncing on the ids.
pub fn flushDeferred(t: *Trunk, ctx: *ForwardCtx) !void {
    try trunkHookTry("flushDeferred", .{ t, ctx });
}

/// `flushDeferred` over the rows of one grouped forward, with one sync.
pub fn flushDeferredGroup(t: *Trunk, ctxs: []const *ForwardCtx) !void {
    try trunkHookTry("flushDeferredGroup", .{ t, ctxs });
}

/// Drops what a failed forward over lazy ids left for the host.
pub fn discardDeferred(t: *Trunk, ctx: *ForwardCtx) void {
    trunkHook("discardDeferred", .{ t, ctx });
}

/// The stream the sampler and the token arrays run on after a forward of `t`: an arch whose forward runs on the engine
/// of our own answers its stream (`State.outStream`); every other answers `s`, the stream it forwarded on.
pub fn outStream(t: *const Trunk, s: mlx.mlx_stream) mlx.mlx_stream {
    var out = s;
    inline for (tags) |tg| {
        if (comptime has(Decl(tg, "State"), "outStream")) out = @field(t.arch_state, @tagName(tg)).outStream(out);
    }
    return out;
}

/// The M-RoPE position table the forward's request carries; null for a text-only request or a build whose archs
/// rotate without one.
pub fn mropeOf(c: *const Ctx) ?mrope.PositionContext {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "Ctx"), "mrope")) if (@field(c, @tagName(t)).mrope()) |p| return p;
    }
    return null;
}

/// A layer-at-a-time capture forwards one layer from `input`, the stream entering it (null: the embedding);
/// `skip_ple` when the layer is not the one that injects the PLE.
pub fn setLayerCapture(c: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "Ctx"), "setLayerCapture")) @field(c, @tagName(t)).setLayerCapture(input, skip_ple);
    }
}

/// Points the forward at the request's M-RoPE table, borrowed from the slot.
pub fn setMrope(c: *Ctx, pos: ?[]const i32, total: usize, delta: i32) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "Ctx"), "setMrope")) @field(c, @tagName(t)).setMrope(pos, total, delta);
    }
}

/// Marks the forward a speculative verify block (`on`) for `config`'s arch, where its verify rows keep their decode
/// tick's arithmetic; a no-op for an arch that needs no mark.
pub fn setVerifyRows(config: *const model.ModelConfig, c: *Ctx, on: bool) void {
    const tag = arch_config.tagOf(config) orelse return;
    switch (tag) {
        inline else => |t| if (comptime has(Decl(t, "Ctx"), "setVerifyRows")) @field(c, @tagName(t)).setVerifyRows(on),
    }
}

/// The widest verify block whose rows keep their decode tick's arithmetic on `config`'s arch; null where every width
/// does.
pub fn verifyRowsMax(config: *const model.ModelConfig) ?usize {
    const tag = arch_config.tagOf(config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(Decl(t, "Ctx"), "verifyRowsMax")) Decl(t, "Ctx").verifyRowsMax(config) else null,
    };
}

/// Logs the per-request meters the forward's context tallied, and resets them.
pub fn logMeters(c: *Ctx) void {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "Ctx"), "logMeters")) @field(c, @tagName(t)).logMeters();
    }
}

/// The arch's state rewinds across a speculative verify, so its own MTP head may draft.
pub fn specRollsBack(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "specRollsBack")) if (@field(s, @tagName(t)).specRollsBack()) return true;
    }
    return false;
}

/// The loaded arch verifies several draft rows through the trunk's row kernels: the single-verify features, the
/// grouped MoE rows and a rollback captured per row.
pub fn rowVerify(s: *const State) bool {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "rowVerify")) if (@field(s, @tagName(t)).rowVerify()) return true;
    }
    return false;
}

/// The KV cache of the loaded arch's MTP head when it rides the trunk; null without one.
pub fn headCache(s: *const State) ?*const trunk.KVCache {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "headCache")) if (@field(s, @tagName(t)).headCache()) |c| return c;
    }
    return null;
}

/// The SSM entry that head's own state rides; null without one.
pub fn headEntry(s: *State) ?*trunk.SSMCacheEntry {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "headEntry")) if (@field(s, @tagName(t)).headEntry()) |e| return e;
    }
    return null;
}

/// Whether one grouped forward verifies these rows; false leaves them to a forward each.
pub fn verifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime has(S, "verifyRowsGrouped")) if (S.verifyRowsGrouped(t, token_rows, ctxs)) return true;
    }
    return false;
}

/// The grouped forward `verifyRowsGrouped` admitted.
pub fn forwardVerifyRowsGrouped(t: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx, logits: []mlx.mlx_array, last: []mlx.mlx_array, all: []mlx.mlx_array) !void {
    inline for (tags) |tag| {
        const S = Decl(tag, "State");
        if (comptime has(S, "forwardVerifyRowsGrouped")) return S.forwardVerifyRowsGrouped(t, token_rows, ctxs, logits, last, all);
    }
    return error.NoGroupedVerify;
}

/// The arch's own token embedding; null leaves the trunk's.
pub fn rawEmbedding(s: *const State, ids: mlx.mlx_array) !?mlx.mlx_array {
    inline for (tags) |t| {
        if (comptime has(Decl(t, "State"), "rawEmbedding")) if (try @field(s, @tagName(t)).rawEmbedding(ids)) |e| return e;
    }
    return null;
}

/// What a trunk arch's `State.init` reads once the trunk's weights are evaluated.
pub const InitArgs = struct {
    allocator: std.mem.Allocator,
    config: *const model.ModelConfig,
    weights: *model_weights.Weights,
    prefix: []const u8,
    name_buf: *[256]u8,
    s: mlx.mlx_stream,
    /// Arrays the load made that the trunk frees with its own.
    owned_bf16: *?[]mlx.mlx_array,
};

/// Fills the state of the arch `args.config` names, last in the trunk's construction: nothing after it can fail, so a
/// `State.init` that fails releases what it made. Returns the expert engine of a streamed load.
/// The loop adapter's LoRA delta for one visit; null on a plain pack, pass 0, or an arch without a looped decoder.
pub fn loopLoraDelta(t: *Trunk, pass: u32, coda: bool, layer: u32, subkey: []const u8, x: mlx.mlx_array) !?mlx.mlx_array {
    inline for (tags) |tg| {
        if (t.arch == tg) return if (comptime has(Decl(tg, "State"), "loopLoraDelta"))
            try @field(t.arch_state, @tagName(tg)).loopLoraDelta(t, pass, coda, layer, subkey, x)
        else
            null;
    }
    return null;
}

pub fn initState(s: *State, args: InitArgs) !?Trunk.ExpertStreamParts {
    const tag = arch_config.tagOf(args.config) orelse return null;
    return switch (tag) {
        inline else => |t| if (comptime has(Decl(t, "State"), "init")) try @field(s, @tagName(t)).init(args) else null,
    };
}

/// The arch's argmax-only readout of `x` through `t`'s head; null reads the full head.
pub fn headShortlist(t: *const Trunk, x: mlx.mlx_array) !?mlx.mlx_array {
    inline for (tags) |tg| {
        if (comptime has(Decl(tg, "State"), "headShortlist")) if (try @field(t.arch_state, @tagName(tg)).headShortlist(t, x)) |out| return out;
    }
    return null;
}

/// The archs whose `Ctx` points at a request the slot owns beside its KV cache.
pub const request_archs = blk: {
    var list: [tags.len]registry.Tag = undefined;
    var n: usize = 0;
    for (tags) |t| if (Decl(t, "Ctx") != void and @hasField(Decl(t, "Ctx"), "request")) {
        list[n] = t;
        n += 1;
    };
    const out = list[0..n].*;
    break :blk out;
};

/// Whether the arch `t` keeps a slot request.
pub fn keepsRequest(comptime t: registry.Tag) bool {
    for (request_archs) |r| if (r == t) return true;
    return false;
}

/// The request type the arch `t`'s `Ctx` points at.
pub fn RequestType(comptime t: registry.Tag) type {
    return @typeInfo(@typeInfo(@FieldType(Decl(t, "Ctx"), "request")).optional.child).pointer.child;
}

/// The arch tag of a request member's name.
fn tagOf(comptime m: anytype) registry.Tag {
    return @field(registry.Tag, @tagName(m));
}

/// A union over `request_archs`, each member of the type `Of(t)` gives.
fn RequestUnion(comptime Of: fn (comptime registry.Tag) type) type {
    var names: [request_archs.len][]const u8 = undefined;
    var values: [request_archs.len]u8 = undefined;
    var types: [request_archs.len]type = undefined;
    for (request_archs, &names, &values, &types, 0..) |t, *name, *value, *ty, i| {
        name.* = @tagName(t);
        value.* = i;
        ty.* = Of(t);
    }
    return @Union(.auto, @Enum(u8, .exhaustive, &names, &values), &names, &types, &@splat(.{}));
}

fn RequestPtr(comptime t: registry.Tag) type {
    return *RequestType(t);
}

/// Stands in for the slot request in a build where no arch keeps one: there is never one to hold.
pub const NoRequest = struct {
    pub fn deinit(_: *NoRequest) void {}
    pub fn reset(_: *NoRequest) void {}
    pub fn residentBytes(_: *const NoRequest) u64 {
        return 0;
    }
};

/// The request a slot owns beside its KV cache: a member for each arch that keeps one, and one member a slot (its
/// model's arch), never two.
pub const SlotRequest = if (request_archs.len == 0) NoRequest else struct {
    member: RequestUnion(RequestType),

    pub fn of(comptime t: registry.Tag, request: RequestType(t)) @This() {
        return .{ .member = @unionInit(@FieldType(@This(), "member"), @tagName(t), request) };
    }

    /// The arch `t`'s request, null when the slot holds another arch's.
    pub fn as(self: *@This(), comptime t: registry.Tag) ?*RequestType(t) {
        return switch (self.member) {
            inline else => |*r, m| if (comptime tagOf(m) == t) r else null,
        };
    }

    /// Its member, as a forward context reaches it.
    pub fn ref(self: *@This()) RequestRef {
        return switch (self.member) {
            inline else => |*r, m| .{ .member = @unionInit(@FieldType(RequestRef, "member"), @tagName(m), r) },
        };
    }

    pub fn deinit(self: *@This()) void {
        switch (self.member) {
            inline else => |*r| r.deinit(),
        }
    }

    pub fn reset(self: *@This()) void {
        switch (self.member) {
            inline else => |*r| r.reset(),
        }
    }

    pub fn residentBytes(self: *const @This()) u64 {
        return switch (self.member) {
            inline else => |*r| r.residentBytes(),
        };
    }
};

/// The request a forward context carries: a pointer at the member of the arch whose `Ctx.request` is set.
pub const RequestRef = if (request_archs.len == 0) struct {
    pub fn arch(_: RequestRef) registry.Tag {
        unreachable;
    }
    pub fn position(_: RequestRef) usize {
        unreachable;
    }
} else struct {
    member: RequestUnion(RequestPtr),

    /// The arch whose request this is.
    pub fn arch(self: RequestRef) registry.Tag {
        return switch (self.member) {
            inline else => |_, m| tagOf(m),
        };
    }

    /// The positions the request holds: its `position()`, else its `offset`.
    pub fn position(self: RequestRef) usize {
        return switch (self.member) {
            inline else => |r| if (comptime @hasDecl(@TypeOf(r.*), "position")) r.position() else r.offset,
        };
    }
};

/// The request a forward context carries; null when it carries none.
pub fn requestOf(ctx: *const ForwardCtx) ?RequestRef {
    inline for (request_archs) |t| {
        if (@field(ctx.arch_ctx, @tagName(t)).request) |r| return .{ .member = @unionInit(@FieldType(RequestRef, "member"), @tagName(t), r) };
    }
    return null;
}

/// The context a slot's forward carries: the arch of the slot's request pointed at its member.
pub fn ctxForSlot(request: ?*SlotRequest) Ctx {
    var out: Ctx = .{};
    if (comptime request_archs.len == 0) return out;
    const r = request orelse return out;
    switch (r.member) {
        inline else => |*own, m| @field(out, @tagName(m)).request = own,
    }
    return out;
}

test "a slot request is one arch's: each arch that keeps one has its own member, and the context points only its own arch at it" {
    if (comptime request_archs.len == 0) return error.SkipZigTest;
    inline for (request_archs) |t| {
        var r = SlotRequest.of(t, try RequestType(t).init(std.testing.allocator, 2));
        defer r.deinit();
        try std.testing.expect(r.as(t) != null);
        try std.testing.expectEqual(t, r.ref().arch());
        var fctx: ForwardCtx = undefined;
        fctx.arch_ctx = ctxForSlot(&r);
        try std.testing.expectEqual(t, requestOf(&fctx).?.arch());
        inline for (request_archs) |other| {
            const points = @field(fctx.arch_ctx, @tagName(other)).request != null;
            try std.testing.expectEqual(other == t, points);
            if (other != t) try std.testing.expect(r.as(other) == null);
        }
    }
}

test "arch_state and arch_ctx have a field per enabled arch, its declared type or void" {
    inline for (.{ .{ State, "State" }, .{ Ctx, "Ctx" } }) |c| {
        const names = @typeInfo(c[0]).@"struct".field_names;
        try std.testing.expectEqual(tags.len, names.len);
        inline for (names, tags) |name, t| {
            try std.testing.expectEqualStrings(@tagName(t), name);
            try std.testing.expect(@FieldType(c[0], name) == Decl(t, c[1]));
        }
    }
    const empty: Ctx = .{};
    _ = empty;
}

/// Fields of the engine handles that still name an arch: each arch's S3 stage moves its own into `arch_state` /
/// `arch_ctx` and deletes its lines here. Empty means the seam is done.
const arch_named_fields = [_][]const u8{};

/// Whether `field`'s `_`-separated words hold `term`'s words in a row: `gdn` matches `compiled_gdn_gate`, not `agdn`.
fn namesTerm(comptime field: []const u8, comptime term: []const u8) bool {
    var i: usize = 0;
    while (i + term.len <= field.len) : (i += 1) {
        const starts = i == 0 or field[i - 1] == '_';
        const ends = i + term.len == field.len or field[i + term.len] == '_';
        if (starts and ends and std.mem.eql(u8, field[i..][0..term.len], term)) return true;
    }
    return false;
}

/// The arch name without its version digits (`glm5` -> `glm`), the stem a field naming that arch carries.
fn stem(comptime name: []const u8) []const u8 {
    var n = name.len;
    while (n > 0 and std.ascii.isDigit(name[n - 1])) n -= 1;
    return name[0..n];
}

test "no field of Trunk, ForwardCtx or Slot names an arch beyond the allowlist, and every allowlisted one still exists" {
    comptime {
        @setEvalBranchQuota(200_000);
        const handles = .{ @import("../trunk.zig").Trunk, @import("../trunk.zig").ForwardCtx, @import("../scheduler.zig").Slot };
        var offenders: []const u8 = "";
        var seen: [arch_named_fields.len]bool = @splat(false);
        for (handles) |T| for (@typeInfo(T).@"struct".field_names) |field| {
            const type_name = @typeName(T);
            const qualified = type_name[if (std.mem.lastIndexOfScalar(u8, type_name, '.')) |i| i + 1 else 0..] ++ "." ++ field;
            const names_arch = for (registry.registered_names) |arch| {
                if (std.mem.indexOf(u8, field, stem(arch)) != null) break true;
            } else for (registry.registered_seam_terms) |term| {
                if (namesTerm(field, term)) break true;
            } else false;
            if (names_arch) {
                const at: ?usize = for (arch_named_fields, 0..) |allowed, i| {
                    if (std.mem.eql(u8, allowed, qualified)) break i;
                } else null;
                if (at) |i| {
                    seen[i] = true;
                } else {
                    offenders = offenders ++ " " ++ qualified;
                }
            }
        };
        for (arch_named_fields, seen) |allowed, s| {
            if (!s) offenders = offenders ++ " stale:" ++ allowed;
        }
        if (offenders.len > 0) @compileError("arch-named handle fields:" ++ offenders);
    }
}
