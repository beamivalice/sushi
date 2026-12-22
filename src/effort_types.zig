//! Pure host-tier thinking-effort vocabulary and table data types shared across
//! `src/effort.zig`, `src/arch/chat_vtable.zig`, `src/arch/chat.zig`, and `src/arch/config_types.zig`.
//!
//! Zero internal imports — keeps `effort.zig`, `arch/chat_vtable.zig`, and `arch/chat.zig` acyclic.
const std = @import("std");

/// The engine's thinking-effort vocabulary. Each served arch accepts a subset
/// (`effortArms`); a word outside it is refused. `selectEffortPick` folds Qwen
/// `high`/`max` to `xhigh` and Qwen4 `medium` to `high` and `max` to `xhigh`.
pub const Effort = enum { off, on, minimal, low, medium, high, xhigh, max };

/// One accepted effort word on one arch. `budget` is the decode-time thinking
/// cap in tokens; null = none (a request's own budget still applies). `sends`
/// is what the template's `reasoning_effort` receives (`templateValue`). A fold arm is served as `fold_to`'s arm, with a
/// notice, and is not listed (`isListed`).
pub const EffortArm = struct { effort: Effort, budget: ?i32 = null, sends: Sends = .none, fold_to: ?Effort = null };

pub fn isListed(a: EffortArm) bool {
    return a.fold_to == null;
}

/// What a row puts in the template's `reasoning_effort`: nothing (off), one of the family's words, or DeepSeek's 1-100 scale.
pub const Sends = union(enum) { none, word: Effort, scale: u8 };

/// A scale value the template takes as a word of its own (`chat.scaleEffortFor`).
pub const Preset = struct { word: Effort, value: u8 };

/// A table's rows, in the order the settings page shows them.
pub const table_words = [_]Effort{ .off, .low, .medium, .high, .xhigh, .max };

pub fn rowIndex(e: Effort) ?usize {
    return std.mem.indexOfScalar(Effort, &table_words, e);
}

/// `offered`: served as itself. A row that is not offered is refused, unless it is a built-in fold (`fold_to`), which a
/// file's `offered`, true or false, replaces.
pub const Row = struct { offered: bool, sends: Sends = .none, cap: ?i32 = null, fold_to: ?Effort = null };

/// A served table's offered arms, by value.
pub const Arms = struct {
    buf: [std.enums.values(Effort).len]EffortArm = undefined,
    len: usize = 0,

    pub fn slice(self: *const Arms) []const EffortArm {
        return self.buf[0..self.len];
    }
};

pub const Table = struct {
    rows: [table_words.len]Row,
    default: Effort,
    /// Words outside the table a request may still name, each served at an offered row's arm (e.g. `minimal` taking `low`).
    /// low's, on takes high's); they follow that row as merged, operator edits included.
    aliases: []const Alias = &.{},

    pub const Alias = struct { word: Effort, takes: Effort };

    pub fn row(self: Table, e: Effort) Row {
        return self.rows[rowIndex(e).?];
    }

    /// The fold target a not-offered row is served at now, or null when it is refused.
    pub fn foldsTo(self: Table, e: Effort) ?Effort {
        const r = self.row(e);
        if (r.offered) return null;
        const to = r.fold_to orelse return null;
        return if (self.row(to).offered) to else null;
    }

    /// Every word a request may name: the offered rows, then fold arms for the folds whose target is offered.
    pub fn offeredArms(self: Table) Arms {
        var out: Arms = .{};
        for (self.rows, table_words) |r, w| if (r.offered) {
            out.buf[out.len] = .{ .effort = w, .budget = r.cap, .sends = r.sends };
            out.len += 1;
        } else if (self.foldsTo(w)) |to| {
            out.buf[out.len] = .{ .effort = w, .fold_to = to };
            out.len += 1;
        };
        for (self.aliases) |al| {
            const r = self.row(al.takes);
            if (!r.offered) continue;
            out.buf[out.len] = .{ .effort = al.word, .budget = r.cap, .sends = r.sends };
            out.len += 1;
        }
        return out;
    }
};

/// One family's facts: what its template takes and its built-in table.
pub const Spec = struct {
    section: []const u8,
    label: []const u8,
    words: []const Effort,
    presets: []const Preset = &.{},
    off_offerable: bool = true,
    table: Table,
    sends_why: []const u8,
    off_why: []const u8,
};

/// What an arch offers for `reasoning_effort` (its `<arch>_chat.zig`): a table the settings file can edit, or fixed arms.
pub const Offer = union(enum) { table: Spec, fixed: []const EffortArm };

pub fn makeSpec(comptime section: []const u8, comptime label: []const u8, comptime words: []const Effort, comptime presets: []const Preset, comptime off_offerable: bool, comptime t: Table) Spec {
    comptime var list: []const u8 = "";
    inline for (words, 0..) |w, i| list = list ++ (if (i == 0) "" else if (i + 1 == words.len) " or " else ", ") ++ @tagName(w);
    return .{
        .section = section,
        .label = label,
        .words = words,
        .presets = presets,
        .off_offerable = off_offerable,
        .table = t,
        .sends_why = if (words.len == 0) label ++ " takes a whole number from 1 to 100" else label ++ " takes " ++ list,
        .off_why = label ++ "'s template has no thinking-off switch",
    };
}
