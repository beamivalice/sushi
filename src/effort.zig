const std = @import("std");
const log = @import("log.zig");
const shared_cell = @import("shared_cell.zig");
const effort_types = @import("effort_types.zig");
const arch_chat = @import("arch/chat.zig");
const arch_meta = @import("arch/meta.zig");
const testing = std.testing;

pub const Effort = effort_types.Effort;

pub const SharedState = struct {
    /// Explicit --think default for serving, CLI and later model loads.
    think_effort_flag: ?Effort = null,
    builtin_arms_buf: [all_families.len]Arms = @splat(.{}),
    builtin_arms_ready: std.atomic.Value(bool) = .init(false),
    store_lock: std.atomic.Mutex = .unlocked,
    store: [all_families.len]Edits = @splat(.{}),
};
pub const state_cell = shared_cell.SharedOwned(.text_chat, SharedState, "effort_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// The arm `--think` selects on this arch from its served table; null leaves the model on its own default.
pub fn thinkFlagArm(model_type: []const u8) ?EffortArm {
    const snap = snapshot();
    return thinkFlagArmIn(&snap, model_type);
}

pub fn thinkFlagArmIn(snap: *const Snapshot, model_type: []const u8) ?EffortArm {
    const e = shared().think_effort_flag orelse return null;
    const arms = servedArmsIn(snap, model_type) orelse return null;
    return armForWord(arms.slice(), @tagName(e));
}

pub const EffortArm = effort_types.EffortArm;
pub const isListed = effort_types.isListed;
pub const Sends = effort_types.Sends;
pub const Offer = effort_types.Offer;

/// The editable effort tables, named by their model-settings.json `effort:<family>` section. A family's table is its
/// arch's (`arch/chat.zig`); one whose arch is not built is absent from `families`.
pub const Family = enum {
    qwen4_exp,
    qwen4_moe,
    deepseek_v41,
    mistral5,
    hy_v4_flash,

    pub fn of(model_type: []const u8) ?Family {
        const offer = arch_chat.effortOffer(model_type) orelse return null;
        return switch (offer.*) {
            .table => |t| std.meta.stringToEnum(Family, t.section),
            .fixed => null,
        };
    }

    pub fn built(f: Family) bool {
        return switch (f) {
            inline else => |c| arch_meta.hasEffortSection(@tagName(c)),
        };
    }

    pub fn trySpec(f: Family) ?*const Spec {
        return switch (f) {
            inline else => |c| arch_chat.tableSpec(@tagName(c)),
        };
    }

    pub fn registered(f: Family) bool {
        return f.trySpec() != null;
    }

    pub fn spec(f: Family) *const Spec {
        return f.trySpec() orelse unreachable;
    }

    /// Its template has a thinking-off switch.
    pub fn offOfferable(f: Family) bool {
        return f.spec().off_offerable;
    }

    /// The words its template takes for `reasoning_effort`; empty for a 1-100 scale.
    pub fn sendsWords(f: Family) []const Effort {
        return f.spec().words;
    }

    pub fn takesScale(f: Family) bool {
        return f.spec().words.len == 0;
    }
};

pub const Preset = effort_types.Preset;
pub const Spec = effort_types.Spec;
pub const makeSpec = effort_types.makeSpec;

const all_families = std.enums.values(Family);

/// Per-family arrays (the store, a settings plan) are sized by this and indexed by `@intFromEnum(family)`;
/// `families` is only which slots hold a built arch.
pub const family_count = all_families.len;

pub const families = blk: {
    var out: [all_families.len]Family = undefined;
    var n: usize = 0;
    for (all_families) |f| if (f.built()) {
        out[n] = f;
        n += 1;
    };
    const kept = out[0..n].*;
    break :blk kept;
};

/// Every table has its arch: a test that names a family by value runs only then.
pub const all_built = families.len == family_count;

pub const table_words = effort_types.table_words;
pub const rowIndex = effort_types.rowIndex;
pub const Row = effort_types.Row;
pub const Table = effort_types.Table;
pub const Arms = effort_types.Arms;

/// Whether `f`'s arch chat face is registered at runtime (guards `-Dunits=true -Darchs=<subset>`
/// where arch-independent units compile with all `families` enabled at comptime, but only linked
/// archs register their `ChatVTable` at startup).
pub fn isRegistered(f: Family) bool {
    return f.registered();
}

/// A family's engine-own table (its arch's). Its built-in folds are served at a near word, with a notice.
pub fn builtin(f: Family) Table {
    return f.spec().table;
}

/// Families whose arch `ChatVTable` is registered at runtime (matches `families` in full builds,
/// and the `-Darchs=<subset>` slice in subset `-Dunits=true` builds where `text_chat.o` compiles arch-free).
pub fn activeFamilies(buf: *[family_count]Family) []const Family {
    var n: usize = 0;
    for (families) |f| {
        if (f.registered()) {
            buf[n] = f;
            n += 1;
        }
    }
    return buf[0..n];
}

fn builtinArms() *const [all_families.len]Arms {
    const st = shared();
    if (!st.builtin_arms_ready.load(.acquire)) {
        lockStore();
        defer st.store_lock.unlock();
        if (!st.builtin_arms_ready.load(.monotonic)) {
            for (families) |f| {
                if (f.trySpec()) |s| {
                    st.builtin_arms_buf[@backingInt(f)] = s.table.offeredArms();
                }
            }
            st.builtin_arms_ready.store(true, .release);
        }
    }
    return &st.builtin_arms_buf;
}

/// The built-in offered arms; null = an inherited arch: its effort words keep `responses.effortBudget`.
pub fn effortArms(model_type: []const u8) ?[]const EffortArm {
    const offer = arch_chat.effortOffer(model_type) orelse return null;
    return switch (offer.*) {
        .table => builtinArms()[@backingInt(Family.of(model_type).?)].slice(),
        .fixed => |arms| arms,
    };
}

/// The arms a request is served from now: the family's merged table, MiMo's on/off, null for an inherited arch.
pub fn servedArms(model_type: []const u8) ?Arms {
    const snap = snapshot();
    return servedArmsIn(&snap, model_type);
}

pub fn servedArmsIn(snap: *const Snapshot, model_type: []const u8) ?Arms {
    if (Family.of(model_type)) |f| return merge(f, snap[@backingInt(f)]).offeredArms();
    const built = effortArms(model_type) orelse return null;
    var out: Arms = .{ .len = built.len };
    @memcpy(out.buf[0..built.len], built);
    return out;
}

const scale_text = blk: {
    @setEvalBranchQuota(100_000);
    var t: [101][]const u8 = undefined;
    for (&t, 0..) |*s, i| s.* = std.fmt.comptimePrint("{d}", .{i});
    break :blk t;
};

/// `n` (0-100) as decimal text with static lifetime.
pub fn scaleText(n: u8) []const u8 {
    return scale_text[@min(n, 100)];
}

/// The value the template's `reasoning_effort` receives for `arm` (`chat.templateSettings` maps it per family).
pub fn templateValue(arm: EffortArm) []const u8 {
    return switch (arm.sends) {
        .none => @tagName(arm.effort),
        .word => |w| @tagName(w),
        .scale => |n| scaleText(n),
    };
}

// ── The file's edits ──

pub const RowEdit = struct {
    offered: ?bool = null,
    sends: ?Sends = null,
    /// Outer null: not edited; inner null: no cap.
    cap: ??i32 = null,

    pub fn isEmpty(self: RowEdit) bool {
        return self.offered == null and self.sends == null and self.cap == null;
    }
};

/// One family's changes from its built-in table; a null field keeps the built-in value.
pub const Edits = struct {
    rows: [table_words.len]RowEdit = @splat(.{}),
    default: ?Effort = null,
};

pub fn merge(f: Family, edits: Edits) Table {
    var t = builtin(f);
    for (&t.rows, edits.rows) |*r, e| {
        if (e.offered) |o| {
            r.offered = o;
            r.fold_to = null;
        }
        if (e.sends) |s| r.sends = s;
        if (e.cap) |c| r.cap = c;
    }
    if (edits.default) |d| t.default = d;
    return t;
}

/// Only the fields that differ from the built-in table: what the file stores.
pub fn normalize(f: Family, edits: Edits) Edits {
    const b = builtin(f);
    var out = edits;
    for (&out.rows, b.rows) |*e, r| {
        if (e.offered) |o| if (o == r.offered and r.fold_to == null) {
            e.offered = null;
        };
        if (e.sends) |s| if (std.meta.eql(s, r.sends)) {
            e.sends = null;
        };
        if (e.cap) |c| if (c == r.cap) {
            e.cap = null;
        };
    }
    if (out.default) |d| if (d == b.default) {
        out.default = null;
    };
    return out;
}

/// A field the file or a save names that the family's template cannot take. `key` is the row word or "default".
pub const Problem = struct { key: []const u8, field: []const u8 = "", why: []const u8 };

pub fn checkOffered(f: Family, word: Effort, offered: bool) ?[]const u8 {
    if (word == .off and offered and !f.offOfferable()) return f.spec().off_why;
    return null;
}

pub fn checkSends(f: Family, word: Effort, s: Sends) ?[]const u8 {
    if (word == .off) return if (s == .none) null else "off turns thinking off and sends no effort";
    const ok = if (f.takesScale()) s == .scale and s.scale >= 1 and s.scale <= 100 else s == .word and std.mem.indexOfScalar(Effort, f.sendsWords(), s.word) != null;
    return if (ok) null else f.spec().sends_why;
}

pub fn checkCap(word: Effort, cap: ?i32) ?[]const u8 {
    if (word == .off) return if (cap == null) null else "off has no thinking to cap";
    if (cap) |c| if (c < 1) return "a cap is a whole number of tokens, 1 or more, or blank for none";
    return null;
}

/// Why a merged table cannot be served, or null.
pub fn checkTable(t: Table) ?Problem {
    if (!t.row(t.default).offered) return .{ .key = "default", .why = "the default word must be offered" };
    for (t.rows, table_words) |r, w| {
        if (r.offered and w != .off and r.sends == .none and r.fold_to == null) {
            return .{ .key = @tagName(w), .field = "sends", .why = "an offered level must send an effort value" };
        }
    }
    return null;
}

/// `edits` with whatever leaves the default word unoffered or an offered non-`off` row sending nothing dropped:
/// offending rows first, then the file's default, then its `offered: false` on the builtin default.
pub fn servable(f: Family, edits: Edits) Edits {
    var out = edits;
    const b = builtin(f);
    const merged = merge(f, out);
    for (&out.rows, b.rows, merged.rows, table_words) |*e, br, mr, w| {
        if (mr.offered and w != .off and mr.sends == .none and mr.fold_to == null) {
            if (e.sends) |s| if (s == .none and br.sends != .none) {
                e.sends = null;
            };
            if (e.offered != null and (!br.offered or br.fold_to != null or br.sends == .none)) {
                e.offered = null;
            }
        }
    }
    if (checkTable(merge(f, out)) == null) return out;
    out.default = null;
    if (checkTable(merge(f, out)) == null) return out;
    out.rows[rowIndex(b.default).?].offered = null;
    return out;
}

fn wordKey(key: []const u8) ?Effort {
    const e = std.meta.stringToEnum(Effort, key) orelse return null;
    return if (rowIndex(e) != null) e else null;
}

fn note(problem: *?Problem, p: Problem) void {
    if (problem.* == null) problem.* = p;
}

/// One row object; a field the template cannot take is skipped and the first one lands in `problem`.
pub fn parseRow(f: Family, word: Effort, v: std.json.Value, problem: *?Problem) RowEdit {
    const key = @tagName(word);
    var out: RowEdit = .{};
    if (v != .object) {
        note(problem, .{ .key = key, .why = "a row is an object of offered, sends and cap" });
        return out;
    }
    var it = v.object.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const x = kv.value_ptr.*;
        if (std.mem.eql(u8, name, "offered")) {
            if (x != .bool) {
                note(problem, .{ .key = key, .field = "offered", .why = "offered is true or false" });
            } else if (checkOffered(f, word, x.bool)) |why| {
                note(problem, .{ .key = key, .field = "offered", .why = why });
            } else out.offered = x.bool;
        } else if (std.mem.eql(u8, name, "sends")) {
            const s: ?Sends = switch (x) {
                .integer => |i| if (f.takesScale() and i >= 1 and i <= 100) Sends{ .scale = std.math.cast(u8, i).? } else null,
                .string => |text| if (!f.takesScale()) (if (std.meta.stringToEnum(Effort, text)) |e| Sends{ .word = e } else null) else null,
                else => null,
            };
            if (s == null or checkSends(f, word, s.?) != null) {
                note(problem, .{ .key = key, .field = "sends", .why = checkSends(f, word, s orelse .{ .word = .on }) orelse "not a value this template takes" });
            } else out.sends = s;
        } else if (std.mem.eql(u8, name, "cap")) {
            const cap: ?i32 = switch (x) {
                .null => null,
                .integer => |i| if (i >= 1) std.math.cast(i32, i) orelse 0 else 0,
                else => 0,
            };
            if (checkCap(word, cap)) |why| {
                note(problem, .{ .key = key, .field = "cap", .why = why });
            } else out.cap = cap;
        } else note(problem, .{ .key = key, .field = name, .why = "not a field of an effort row" });
    }
    return out;
}

/// The `default` value: a table word; null with a problem otherwise.
pub fn parseDefault(v: std.json.Value, problem: *?Problem) ?Effort {
    if (v == .string) if (wordKey(v.string)) |e| return e;
    note(problem, .{ .key = "default", .why = "the default is one of off, low, medium, high, xhigh, max" });
    return null;
}

pub const Parsed = struct { edits: Edits, problem: ?Problem };

/// One family's file section. Every bad field is skipped; the first is returned for a save to refuse, and `log_problems`
/// (a load) logs each one.
pub fn parseSection(f: Family, v: std.json.Value, log_problems: bool) Parsed {
    var out: Parsed = .{ .edits = .{}, .problem = null };
    if (v != .object) {
        out.problem = .{ .key = "", .why = "the section is an object" };
        if (log_problems) log.warn("[effort] model-settings.json effort:{s}: not an object, ignored\n", .{@tagName(f)});
        return out;
    }
    var it = v.object.iterator();
    while (it.next()) |kv| {
        var problem: ?Problem = null;
        const name = kv.key_ptr.*;
        if (std.mem.eql(u8, name, "default")) {
            out.edits.default = parseDefault(kv.value_ptr.*, &problem);
        } else if (wordKey(name)) |word| {
            out.edits.rows[rowIndex(word).?] = parseRow(f, word, kv.value_ptr.*, &problem);
        } else problem = .{ .key = name, .why = "not an effort word" };
        if (problem) |p| {
            if (log_problems) log.warn("[effort] model-settings.json effort:{s}.{s}{s}{s}: {s}; ignored\n", .{ @tagName(f), p.key, if (p.field.len > 0) "." else "", p.field, p.why });
            note(&out.problem, p);
        }
    }
    return out;
}

/// A row's stored fields as the file spells them.
pub fn rowJson(arena: std.mem.Allocator, f: Family, e: RowEdit) !std.json.Value {
    _ = f;
    var obj: std.json.ObjectMap = .empty;
    if (e.offered) |o| try obj.put(arena, "offered", .{ .bool = o });
    if (e.sends) |s| try obj.put(arena, "sends", switch (s) {
        .none => .null,
        .word => |w| .{ .string = @tagName(w) },
        .scale => |n| .{ .integer = n },
    });
    if (e.cap) |c| try obj.put(arena, "cap", if (c) |n| .{ .integer = n } else .null);
    return .{ .object = obj };
}

/// The model-settings.json section a family's table lives in; a model's key is an absolute path, so the two never meet.
pub fn sectionName(buf: []u8, f: Family) []const u8 {
    return std.fmt.bufPrint(buf, "effort:{s}", .{@tagName(f)}) catch unreachable;
}

// ── The served tables ──

fn lockStore() void {
    const st = shared();
    while (!st.store_lock.tryLock()) std.atomic.spinLoopHint();
}

/// Makes `edits` the family's table from the next request on; the caller has checked it (`servable`).
pub fn publish(f: Family, edits: Edits) void {
    const st = shared();
    lockStore();
    defer st.store_lock.unlock();
    st.store[@backingInt(f)] = edits;
}

pub fn publishedEdits(f: Family) Edits {
    const st = shared();
    lockStore();
    defer st.store_lock.unlock();
    return st.store[@backingInt(f)];
}

/// Every family's edits in one read: a request resolves against one table throughout while a save publishes another.
pub const Snapshot = [all_families.len]Edits;

pub fn snapshot() Snapshot {
    const st = shared();
    lockStore();
    defer st.store_lock.unlock();
    return st.store;
}

pub fn table(f: Family) Table {
    return merge(f, publishedEdits(f));
}

pub fn fileDefaultIn(snap: *const Snapshot, model_type: []const u8) ?Effort {
    return snap[@backingInt(Family.of(model_type) orelse return null)].default;
}

/// `none` is an alias of off. `minimal` is listed only where a table aliases it; inherited
/// arches keep its legacy budget (`responses.effortBudget`).
pub fn parseEffort(word: []const u8) ?Effort {
    if (std.mem.eql(u8, word, "none")) return .off;
    return std.meta.stringToEnum(Effort, word);
}

pub fn findEffortArm(arms: []const EffortArm, effort: Effort) ?EffortArm {
    for (arms) |a| if (a.effort == effort) return a;
    return null;
}

/// The effort a word selects (`selectEffortPick`).
pub const EffortPick = struct {
    effort: Effort,
    /// Set when the asked word was re-routed. MiMo's on-fold leaves this null.
    rerouted_from: ?Effort = null,
};

/// The arms a client sees for the words a server lists (`offered`), with the served table's budgets and folds where
/// it knows `model_type`, so the client resolves a word as the server does (`resolve`). An unknown model's arms send
/// their own word, or nothing when it lists only off and on.
pub fn armsForOffered(model_type: ?[]const u8, offered: []const Effort) Arms {
    var out: Arms = .{};
    if (model_type) |mt| if (effortArms(mt)) |base| {
        for (offered) |w| {
            if (out.len >= out.buf.len) break;
            if (findEffortArm(base, w)) |a| {
                out.buf[out.len] = .{ .effort = w, .budget = a.budget, .sends = a.sends };
            } else {
                out.buf[out.len] = .{ .effort = w, .sends = .{ .word = w } };
            }
            out.len += 1;
        }
        for (base) |a| {
            const to = a.fold_to orelse continue;
            if (std.mem.indexOfScalar(Effort, offered, a.effort) != null) continue;
            if (std.mem.indexOfScalar(Effort, offered, to) == null) continue;
            if (out.len >= out.buf.len) break;
            out.buf[out.len] = a;
            out.len += 1;
        }
        return out;
    };
    var binary_only = offered.len > 0;
    for (offered) |w| if (w != .off and w != .on) {
        binary_only = false;
        break;
    };
    for (offered) |w| {
        if (out.len >= out.buf.len) break;
        out.buf[out.len] = .{ .effort = w, .sends = if (binary_only) .none else .{ .word = w } };
        out.len += 1;
    }
    return out;
}

/// The arm `e` selects among `arms` and the word it was re-routed from; null = refused. The server's rule (`resolve`).
pub fn selectEffortPick(arms: []const EffortArm, e: Effort) ?EffortPick {
    const r = resolve(arms, e) orelse return null;
    return .{ .effort = r.arm.effort, .rerouted_from = r.rerouted_from };
}

/// The effort `e` selects among `arms` (`selectEffortPick` without the re-route); null = refused.
pub fn selectEffort(arms: []const EffortArm, e: Effort) ?Effort {
    const r = resolve(arms, e) orelse return null;
    return r.arm.effort;
}

/// `{model} has no `{asked}` effort; served at `{served}`.
pub const effort_reroute_notice = "{s} has no `{s}` effort; served at `{s}`";

pub fn formatEffortRerouteNotice(allocator: std.mem.Allocator, model_name: []const u8, from: Effort, to: Effort) ![]u8 {
    return std.fmt.allocPrint(allocator, effort_reroute_notice, .{ model_name, @tagName(from), @tagName(to) });
}

pub const Resolved = struct { arm: EffortArm, rerouted_from: ?Effort = null };

/// The arm a request for `e` is served from: its own, its fold's target (with the asked word as `rerouted_from`), or
/// on MiMo `on` for every thinking word, silently. Null = refused.
pub fn resolve(arms: []const EffortArm, e: Effort) ?Resolved {
    if (findEffortArm(arms, e)) |a| {
        const to = a.fold_to orelse return .{ .arm = a };
        const target = findEffortArm(arms, to) orelse return null;
        return if (isListed(target)) .{ .arm = target, .rerouted_from = e } else null;
    }
    // A fixed on arm (MiMo's: no word sent) takes any thinking word; a graded table's `on` alias never stands in for
    // a word the operator left unoffered.
    if (e != .off) if (findEffortArm(arms, .on)) |a| if (a.sends == .none) return .{ .arm = a };
    return null;
}

/// The arm a client's effort word selects (`resolve`); null = refused.
pub fn armForWord(arms: []const EffortArm, word: []const u8) ?EffortArm {
    return (resolve(arms, parseEffort(word) orelse return null) orelse return null).arm;
}

/// The words a request may name as themselves, as `/v1/models` lists them.
pub fn listedWords(arms: []const EffortArm, buf: []Effort) []const Effort {
    var n: usize = 0;
    for (arms) |a| if (isListed(a)) {
        buf[n] = a.effort;
        n += 1;
    };
    return buf[0..n];
}

test "DeepSeek-V4.1 serves medium and xhigh as their own words, without a re-route" {
    const arms = effortArms("deepseek_v41") orelse return;
    for ([_]Effort{ .off, .low, .medium, .high, .xhigh, .max }) |e| {
        const pick = selectEffortPick(arms, e).?;
        try testing.expectEqual(e, pick.effort);
        try testing.expect(pick.rerouted_from == null);
    }
}

test "selectEffort: Qwen high and max re-route to xhigh; other unknowns stay refused" {
    const qwen = effortArms("qwen4_exp") orelse return;
    try testing.expectEqual(@as(?Effort, .xhigh), selectEffort(qwen, .high));
    try testing.expectEqual(@as(?Effort, .xhigh), selectEffort(qwen, .max));
    try testing.expectEqual(@as(?Effort, .xhigh), selectEffort(qwen, .xhigh));
    try testing.expectEqual(@as(?Effort, null), selectEffort(qwen, .minimal));
}

test "selectEffortPick: Qwen high and max carry a re-route notice" {
    const qwen = effortArms("qwen4_exp") orelse return;
    const high = selectEffortPick(qwen, .high).?;
    try testing.expectEqual(Effort.xhigh, high.effort);
    try testing.expectEqual(Effort.high, high.rerouted_from.?);
    try testing.expect(selectEffortPick(qwen, .xhigh).?.rerouted_from == null);
    try testing.expect(selectEffortPick(qwen, .minimal) == null);
    const notice = try formatEffortRerouteNotice(testing.allocator, "Qwen3.8-Flash-Next", .high, .xhigh);
    defer testing.allocator.free(notice);
    try testing.expectEqualStrings("Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`", notice);
}

fn parseJson(text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, testing.allocator, text, .{});
}

test "effort table: the built-in tables are the arms each family served before the table" {
    for (families) |f| {
        const arms = servedArms(@tagName(f)).?;
        const before = effortArms(@tagName(f)).?;
        try testing.expectEqual(before.len, arms.len);
        for (arms.slice(), before) |a, b| try testing.expectEqualDeep(b, a);
    }
    try testing.expect(servedArms("not_a_served_arch") == null);
}

test "effort table: a row's template value is its word, or its number on the 1-100 scale" {
    try testing.expectEqualStrings("medium", templateValue(.{ .effort = .high, .sends = .{ .word = .medium } }));
    try testing.expectEqualStrings("62", templateValue(.{ .effort = .medium, .sends = .{ .scale = 62 } }));
    try testing.expectEqualStrings("100", templateValue(.{ .effort = .max, .sends = .{ .scale = 100 } }));
    try testing.expectEqualStrings("on", templateValue(.{ .effort = .on }));
}

test "effort table: the file's fields merge row by row over the built-in table" {
    if (!Family.qwen4_exp.built()) return;
    const parsed = try parseJson(
        \\{"default":"low","high":{"offered":true,"sends":"medium","cap":64},"low":{"cap":null},"medium":{"offered":false}}
    );
    defer parsed.deinit();
    const got = parseSection(.qwen4_exp, parsed.value, false);
    try testing.expect(got.problem == null);
    const t = merge(.qwen4_exp, got.edits);
    try testing.expectEqual(Effort.low, t.default);
    try testing.expectEqualDeep(Row{ .offered = true, .sends = .{ .word = .medium }, .cap = 64 }, t.row(.high));
    try testing.expectEqualDeep(Row{ .offered = true, .sends = .{ .word = .low }, .cap = null }, t.row(.low));
    try testing.expect(!t.row(.medium).offered);
    try testing.expectEqualDeep(builtin(.qwen4_exp).row(.xhigh), t.row(.xhigh));
    const arms = t.offeredArms();
    var listed: [8]Effort = undefined;
    try testing.expectEqualSlices(Effort, &.{ .off, .low, .high, .xhigh }, listedWords(arms.slice(), &listed));
    try testing.expectEqual(Effort.xhigh, findEffortArm(arms.slice(), .max).?.fold_to.?);
    try testing.expectEqualDeep(EffortArm{ .effort = .high, .budget = 64, .sends = .{ .word = .medium } }, findEffortArm(arms.slice(), .high).?);
}

test "effort table: each family's template takes only its own values, on save and on load" {
    const Case = struct { f: Family, body: []const u8, field: []const u8 };
    for ([_]Case{
        .{ .f = .qwen4_exp, .body = "{\"high\":{\"sends\":\"high\"}}", .field = "sends" },
        .{ .f = .qwen4_exp, .body = "{\"low\":{\"sends\":62}}", .field = "sends" },
        .{ .f = .qwen4_moe, .body = "{\"low\":{\"sends\":\"medium\"}}", .field = "sends" },
        .{ .f = .mistral5, .body = "{\"low\":{\"sends\":\"medium\"}}", .field = "sends" },
        .{ .f = .mistral5, .body = "{\"off\":{\"offered\":true}}", .field = "offered" },
        .{ .f = .deepseek_v41, .body = "{\"medium\":{\"sends\":0}}", .field = "sends" },
        .{ .f = .deepseek_v41, .body = "{\"medium\":{\"sends\":101}}", .field = "sends" },
        .{ .f = .deepseek_v41, .body = "{\"medium\":{\"sends\":\"high\"}}", .field = "sends" },
        .{ .f = .deepseek_v41, .body = "{\"medium\":{\"sends\":62.5}}", .field = "sends" },
        .{ .f = .deepseek_v41, .body = "{\"off\":{\"sends\":40}}", .field = "sends" },
        .{ .f = .qwen4_exp, .body = "{\"low\":{\"cap\":0}}", .field = "cap" },
        .{ .f = .qwen4_exp, .body = "{\"low\":{\"cap\":-5}}", .field = "cap" },
        .{ .f = .qwen4_exp, .body = "{\"low\":{\"cap\":\"64\"}}", .field = "cap" },
        .{ .f = .qwen4_exp, .body = "{\"off\":{\"cap\":64}}", .field = "cap" },
        .{ .f = .qwen4_exp, .body = "{\"low\":{\"offered\":\"yes\"}}", .field = "offered" },
        .{ .f = .qwen4_exp, .body = "{\"low\":{\"colour\":1}}", .field = "colour" },
        .{ .f = .qwen4_exp, .body = "{\"ultra\":{\"offered\":true}}", .field = "" },
        .{ .f = .qwen4_exp, .body = "{\"default\":\"ultra\"}", .field = "" },
        .{ .f = .qwen4_exp, .body = "{\"low\":7}", .field = "" },
    }) |c| {
        if (!c.f.built()) continue;
        const parsed = try parseJson(c.body);
        defer parsed.deinit();
        const got = parseSection(c.f, parsed.value, false);
        const p = got.problem orelse return error.TestExpectedProblem;
        try testing.expectEqualStrings(c.field, p.field);
        try testing.expect(p.why.len > 0);
        // The bad field is skipped, so the table it loads is the built-in one.
        try testing.expectEqualDeep(builtin(c.f), merge(c.f, got.edits));
    }
    if (!Family.deepseek_v41.built()) return;
    const good = try parseJson("{\"medium\":{\"sends\":40,\"cap\":64},\"off\":{\"offered\":false}}");
    defer good.deinit();
    const ds = parseSection(.deepseek_v41, good.value, false);
    try testing.expect(ds.problem == null);
    try testing.expectEqualDeep(Row{ .offered = true, .sends = .{ .scale = 40 }, .cap = 64 }, merge(.deepseek_v41, ds.edits).row(.medium));
}

test "effort table: a load keeps the good fields of a row beside a bad one" {
    if (!Family.qwen4_exp.built()) return;
    const parsed = try parseJson("{\"high\":{\"offered\":true,\"sends\":\"ultra\",\"cap\":64}}");
    defer parsed.deinit();
    const got = parseSection(.qwen4_exp, parsed.value, false);
    try testing.expect(got.problem != null);
    try testing.expectEqualDeep(Row{ .offered = true, .sends = .{ .word = .xhigh }, .cap = 64 }, merge(.qwen4_exp, got.edits).row(.high));
}

test "effort table: the default word must be offered; a load that breaks it drops the edit that did" {
    if (!Family.qwen4_exp.built() or !Family.mistral5.built() or !Family.deepseek_v41.built()) return;
    var e: Edits = .{};
    e.rows[rowIndex(.medium).?].offered = false;
    try testing.expectEqualStrings("default", checkTable(merge(.qwen4_exp, e)).?.key);
    const kept = servable(.qwen4_exp, e);
    try testing.expect(merge(.qwen4_exp, kept).row(.medium).offered);
    var d: Edits = .{ .default = .high };
    try testing.expect(checkTable(merge(.qwen4_exp, d)) != null);
    try testing.expect(servable(.qwen4_exp, d).default == null);
    d.rows[rowIndex(.high).?].offered = true;
    try testing.expect(checkTable(merge(.qwen4_exp, d)) == null);
    try testing.expectEqual(@as(?Effort, .high), servable(.qwen4_exp, d).default);
    // Mistral 5 offers no off, so off can never be its default.
    try testing.expect(checkTable(merge(.mistral5, .{ .default = .off })) != null);
    try testing.expect(checkTable(merge(.deepseek_v41, .{ .default = .off })) == null);
    // An unoffered non-off row with `sends == .none` (e.g. Mistral 5 medium/xhigh) must not be offered without a value.
    if (Family.mistral5.built()) {
        for ([_]Effort{ .medium, .xhigh }) |w| {
            var bad: Edits = .{};
            bad.rows[rowIndex(w).?].offered = true;
            const prob = checkTable(merge(.mistral5, bad)) orelse return error.ExpectedProblem;
            try testing.expectEqualStrings(@tagName(w), prob.key);
            try testing.expectEqualStrings("sends", prob.field);
            const cleaned = servable(.mistral5, bad);
            try testing.expect(!merge(.mistral5, cleaned).row(w).offered);
            try testing.expect(checkTable(merge(.mistral5, cleaned)) == null);
        }
    }
}

test "effort table: the file keeps only the fields that differ from the built-in table" {
    if (!Family.qwen4_exp.built() or !Family.deepseek_v41.built()) return;
    var e: Edits = .{ .default = .medium };
    e.rows[rowIndex(.low).?] = .{ .offered = true, .sends = .{ .word = .low }, .cap = @as(?i32, 2048) };
    e.rows[rowIndex(.high).?] = .{ .offered = true, .sends = .{ .word = .xhigh }, .cap = @as(?i32, 64) };
    const n = normalize(.qwen4_exp, e);
    try testing.expect(n.default == null);
    try testing.expect(n.rows[rowIndex(.low).?].isEmpty());
    try testing.expectEqualDeep(RowEdit{ .offered = true, .cap = @as(?i32, 64) }, n.rows[rowIndex(.high).?]);
    var a = std.heap.ArenaAllocator.init(testing.allocator);
    defer a.deinit();
    const v = try rowJson(a.allocator(), .deepseek_v41, .{ .sends = .{ .scale = 40 }, .cap = @as(?i32, null) });
    const text = try std.json.Stringify.valueAlloc(a.allocator(), v, .{});
    try testing.expectEqualStrings("{\"sends\":40,\"cap\":null}", text);
    const back = try parseJson(text);
    defer back.deinit();
    var problem: ?Problem = null;
    try testing.expectEqualDeep(RowEdit{ .sends = .{ .scale = 40 }, .cap = @as(?i32, null) }, parseRow(.deepseek_v41, .medium, back.value, &problem));
    try testing.expect(problem == null);
}

test "effort table: a published table reaches the next lookup, and a reset brings the built-in one back" {
    if (!Family.mistral5.built()) return;
    defer publish(.mistral5, .{});
    var e: Edits = .{};
    e.rows[rowIndex(.low).?].cap = @as(?i32, 64);
    publish(.mistral5, e);
    try testing.expectEqual(@as(?i32, 64), findEffortArm(servedArms("mistral5").?.slice(), .low).?.budget);
    publish(.mistral5, .{});
    try testing.expectEqual(@as(?i32, null), findEffortArm(servedArms("mistral5").?.slice(), .low).?.budget);
}

test "effort table: --think picks its word from the served table" {
    if (!Family.qwen4_exp.built()) return;
    const saved = shared().think_effort_flag;
    defer shared().think_effort_flag = saved;
    defer publish(.qwen4_exp, .{});
    shared().think_effort_flag = .high;
    // Not offered: the old fold serves it at xhigh.
    try testing.expectEqual(Effort.xhigh, thinkFlagArm("qwen4_exp").?.effort);
    var e: Edits = .{};
    e.rows[rowIndex(.high).?] = .{ .offered = true, .sends = .{ .word = .medium }, .cap = @as(?i32, 64) };
    publish(.qwen4_exp, e);
    try testing.expectEqualDeep(EffortArm{ .effort = .high, .budget = 64, .sends = .{ .word = .medium } }, thinkFlagArm("qwen4_exp").?);
}

test "effort table: only the built-in folds fold; a file's offered false refuses the word" {
    if (!Family.qwen4_exp.built() or !Family.deepseek_v41.built()) return;
    const arms = builtin(.qwen4_exp).offeredArms();
    const high = resolve(arms.slice(), .high).?;
    try testing.expectEqual(Effort.xhigh, high.arm.effort);
    try testing.expectEqual(Effort.high, high.rerouted_from.?);
    try testing.expect(resolve(arms.slice(), .minimal) == null);
    var e: Edits = .{};
    e.rows[rowIndex(.high).?].offered = false;
    try testing.expect(!normalize(.qwen4_exp, e).rows[rowIndex(.high).?].isEmpty());
    const refused = merge(.qwen4_exp, e).offeredArms();
    try testing.expect(resolve(refused.slice(), .high) == null);
    try testing.expectEqual(Effort.max, resolve(refused.slice(), .max).?.rerouted_from.?);
    // A fold whose target is no longer offered is refused too.
    var x: Edits = .{};
    x.rows[rowIndex(.xhigh).?].offered = false;
    const no_target = merge(.qwen4_exp, x).offeredArms();
    try testing.expect(resolve(no_target.slice(), .high) == null);
    try testing.expect(resolve(no_target.slice(), .xhigh) == null);
    // DeepSeek has no folds: a word turned off is refused.
    var d: Edits = .{};
    d.rows[rowIndex(.medium).?].offered = false;
    try testing.expect(resolve(merge(.deepseek_v41, d).offeredArms().slice(), .medium) == null);
}

fn armsText(a: std.mem.Allocator, arms: []const EffortArm) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    for (arms) |arm| {
        try out.print(a, "{s}", .{@tagName(arm.effort)});
        if (arm.budget) |b| try out.print(a, ":cap{d}", .{b});
        switch (arm.sends) {
            .none => {},
            .word => |w| try out.print(a, ":={s}", .{@tagName(w)}),
            .scale => |n| try out.print(a, ":={d}", .{n}),
        }
        if (arm.fold_to) |t| try out.print(a, ":->{s}", .{@tagName(t)});
        try out.append(a, ' ');
    }
    return out.toOwnedSlice(a);
}

test "every served model type offers the effort arms it always did" {
    const Case = struct { model_type: []const u8, arms: []const u8, section: ?[]const u8 };
    for ([_]Case{
        .{ .model_type = "qwen4_exp", .arms = "off low:cap2048:=low medium:cap8192:=medium high:->xhigh xhigh:=xhigh max:->xhigh ", .section = "qwen4_exp" },
        .{ .model_type = "qwen4_moe", .arms = "off low:=low medium:->high high:=high xhigh:=xhigh max:->xhigh ", .section = "qwen4_moe" },
        .{ .model_type = "deepseek_v41", .arms = "off low:=50 medium:=62 high:=75 xhigh:=87 max:=100 ", .section = "deepseek_v41" },
        .{ .model_type = "mistral5", .arms = "low:=low high:=high max:=max ", .section = "mistral5" },
        .{ .model_type = "hy_v4_flash", .arms = "off low:cap2048:=high medium:cap16384:=high high:=high xhigh:=high max:=high minimal:cap2048:=high on:=high ", .section = "hy_v4_flash" },
    }) |c| {
        const arms = effortArms(c.model_type) orelse continue;
        const text = try armsText(testing.allocator, arms);
        defer testing.allocator.free(text);
        try testing.expectEqualStrings(c.arms, text);
        const served = servedArms(c.model_type).?;
        const served_text = try armsText(testing.allocator, served.slice());
        defer testing.allocator.free(served_text);
        try testing.expectEqualStrings(c.arms, served_text);
        if (Family.of(c.model_type)) |f| {
            try testing.expectEqualStrings(c.section.?, @tagName(f));
        } else try testing.expect(c.section == null);
    }
    try testing.expect(effortArms("mistral") == null);
    try testing.expect(Family.of("mistral") == null);
}

test "effort table: all_built is true when all served arches are built" {
    if (arch_meta.has("qwen4") and arch_meta.has("dsv41") and arch_meta.has("mistral5") and arch_meta.has("hy4flash")) {
        try testing.expect(all_built);
    }
}

test "effort.servable guarantees checkTable passes for fold rows and sends=.none edits" {
    for (std.enums.values(Family)) |f| {
        if (!f.built()) continue;
        const b = builtin(f);
        for (b.rows, table_words, 0..) |br, w, idx| {
            if (w == .off) continue;
            // Fold row with sends == .none edited with offered = true and no sends.
            if (br.fold_to != null and br.sends == .none) {
                var e: Edits = .{};
                e.rows[idx].offered = true;
                const s = servable(f, e);
                try testing.expectEqual(@as(?Problem, null), checkTable(merge(f, s)));
            }
            // Built-in offered non-off row edited with sends = .none (with and without offered = true).
            if (br.offered and br.sends != .none) {
                var e1: Edits = .{};
                e1.rows[idx].sends = .none;
                try testing.expectEqual(@as(?Problem, null), checkTable(merge(f, servable(f, e1))));
                var e2: Edits = .{};
                e2.rows[idx].offered = true;
                e2.rows[idx].sends = .none;
                try testing.expectEqual(@as(?Problem, null), checkTable(merge(f, servable(f, e2))));
            }
        }
    }
}

test "effort: unregistered arch family under -Dunits -Darchs subset does not panic in builtinArms" {
    const chat_vtable = @import("arch/chat_vtable.zig");
    if (comptime !@hasField(arch_meta.Tag, "qwen4") or !@hasField(arch_meta.Tag, "mistral5")) return;
    chat_vtable.ensureRegistered();
    const tbl = chat_vtable.table_cell.get();
    const saved_entries = tbl.entries;
    const saved_ordered = tbl.ordered;
    const saved_count = tbl.count;
    const st = shared();
    const saved_ready = st.builtin_arms_ready.load(.acquire);
    const saved_buf = st.builtin_arms_buf;
    defer {
        tbl.entries = saved_entries;
        tbl.ordered = saved_ordered;
        tbl.count = saved_count;
        st.builtin_arms_buf = saved_buf;
        st.builtin_arms_ready.store(saved_ready, .release);
    }

    // Drop qwen4 from the runtime chat_vtable (simulating `-Dunits=true -Darchs=mistral5`).
    const qwen_idx = @intFromEnum(@field(arch_meta.Tag, "qwen4"));
    tbl.entries[qwen_idx] = null;
    var n: usize = 0;
    for (tbl.entries) |opt| {
        if (opt) |vt| {
            tbl.ordered[n] = vt;
            n += 1;
        }
    }
    tbl.count = n;
    st.builtin_arms_ready.store(false, .release);

    // Calling effortArms for a registered arch must not panic on unregistered families.
    try testing.expect(!isRegistered(.qwen4_exp));
    try testing.expect(!isRegistered(.qwen4_moe));
    try testing.expect(isRegistered(.mistral5));
    const arms = effortArms("mistral5") orelse return error.TestUnexpectedResult;
    try testing.expect(arms.len > 0);
    try testing.expect(effortArms("qwen4_exp") == null);
}

test "effort.builtinArms skips unregistered arch families under subset vtable registration" {
    const chat_vtable = @import("arch/chat_vtable.zig");
    chat_vtable.ensureRegistered();
    const tbl = chat_vtable.table_cell.get();
    if (tbl.count < 2) return;

    const saved_tbl = tbl.*;
    const saved_ready = shared().builtin_arms_ready.load(.acquire);
    const saved_buf = shared().builtin_arms_buf;
    defer {
        tbl.* = saved_tbl;
        shared().builtin_arms_buf = saved_buf;
        shared().builtin_arms_ready.store(saved_ready, .release);
    }

    // Simulate `-Dunits=true -Darchs=<subset>`: only the first registered arch's ChatVTable is active,
    // while `effort.families` still contains every family compiled into arch-free `text_chat.o`.
    const kept_vt = saved_tbl.ordered[0];
    tbl.entries = @splat(null);
    tbl.entries[@intFromEnum(kept_vt.tag)] = kept_vt;
    tbl.ordered[0] = kept_vt;
    tbl.count = 1;
    shared().builtin_arms_buf = @splat(.{});
    shared().builtin_arms_ready.store(false, .release);

    const model_type = arch_meta.modelTypesOfTag(kept_vt.tag)[0];
    const arms = effortArms(model_type) orelse return error.ExpectedEffortArms;
    try testing.expect(arms.len > 0);
}

test "effort.builtinArms initializes cleanly under concurrent readers" {
    if (families.len == 0) return;
    const saved_ready = shared().builtin_arms_ready.load(.acquire);
    const saved_buf = shared().builtin_arms_buf;
    defer {
        shared().builtin_arms_buf = saved_buf;
        shared().builtin_arms_ready.store(saved_ready, .release);
    }

    const model_type = @tagName(families[0]);
    const want = effortArms(model_type) orelse return;
    const expected_len = want.len;

    const Worker = struct {
        fn run(mt: []const u8, exp_len: usize, ok: *std.atomic.Value(bool)) void {
            const got = effortArms(mt) orelse {
                ok.store(false, .release);
                return;
            };
            if (got.len != exp_len) ok.store(false, .release);
        }
    };

    for (0..8) |_| {
        shared().builtin_arms_buf = @splat(.{});
        shared().builtin_arms_ready.store(false, .release);
        var ok = std.atomic.Value(bool).init(true);
        var threads: [4]std.Thread = undefined;
        for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Worker.run, .{ model_type, expected_len, &ok });
        for (&threads) |*t| t.join();
        try testing.expect(ok.load(.acquire));
    }
}
