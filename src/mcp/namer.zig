//! Curated 260-word auto-namer for MCP Board workers (`<adj>-<noun>-<seq>`).
//!
//! Pure, MLX-free, project-agnostic host-tier module:
//! - Exactly 260 curated lowercase ASCII words: 26 letters (A..Z) × (5 adjectives + 5 nouns)
//!   = 130 adjectives × 130 nouns = 16,900 crisp, non-offensive pairings.
//! - Comptime validation enforces `^[a-z]{3,10}$`, exact A..Z letter grouping, zero duplicates
//!   across all 260 words, zero reserved broadcast/system words, and max length ≤ `MAX_AGENT_NAME_BYTES`.
//! - `SessionNamer` provides thread-safe non-consuming `suggest()` previews and atomic `reserve()`
//!   with a monotonic sequence counter (`1, 2, 3, ...`) that never collides with active or
//!   previously spawned worker names and never reuses a killed worker's sequence number.
const std = @import("std");
const mcp_board = @import("board.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const MAX_AGENT_NAME_BYTES: usize = mcp_board.MAX_AGENT_NAME_BYTES;

/// Maximum monotonic auto-generated sequence number (12 decimal digits).
/// Even the longest `<adj>-<noun>-<seq>` (`9 + 1 + 9 + 1 + 12 = 32`) fits in `MAX_AGENT_NAME_BYTES`.
pub const MAX_AUTO_SEQ: u64 = 999_999_999_999;

pub const LETTERS_COUNT: usize = 26;
pub const WORDS_PER_LETTER: usize = 5;
pub const ADJECTIVES_COUNT: usize = LETTERS_COUNT * WORDS_PER_LETTER;
pub const NOUNS_COUNT: usize = LETTERS_COUNT * WORDS_PER_LETTER;
pub const TOTAL_WORDS: usize = ADJECTIVES_COUNT + NOUNS_COUNT;
pub const TOTAL_PAIRINGS: usize = ADJECTIVES_COUNT * NOUNS_COUNT;

/// Exact 130 curated lowercase adjectives (5 per letter A..Z).
pub const ADJECTIVES = [ADJECTIVES_COUNT][]const u8{
    // A
    "amber",     "agile",   "arctic",  "astral",   "atomic",
    // B
    "brisk",     "bronze",  "bright",  "bold",     "breezy",
    // C
    "cobalt",    "crisp",   "calm",    "clever",   "copper",
    // D
    "daring",    "dusk",    "deft",    "dapper",   "dense",
    // E
    "eager",     "ember",   "emerald", "even",     "exact",
    // F
    "fierce",    "flint",   "frost",   "fleet",    "fluent",
    // G
    "golden",    "granite", "gentle",  "glint",    "grand",
    // H
    "honey",     "hardy",   "hasty",   "hollow",   "humble",
    // I
    "ivory",     "iron",    "icy",     "indigo",   "intact",
    // J
    "jade",      "jaunty",  "jolly",   "jagged",   "just",
    // K
    "keen",      "kind",    "kinetic", "khaki",    "knitted",
    // L
    "lightning", "lucid",   "lively",  "lunar",    "loyal",
    // M
    "maple",     "misty",   "mighty",  "mellow",   "marble",
    // N
    "nimble",    "noble",   "nordic",  "neat",     "nova",
    // O
    "obsidian",  "ochre",   "onyx",    "open",     "orbital",
    // P
    "plucky",    "polar",   "primal",  "prism",    "pure",
    // Q
    "quartz",    "quick",   "quiet",   "quirky",   "quaint",
    // R
    "rapid",     "ruby",    "rustic",  "radiant",  "rugged",
    // S
    "silver",    "solar",   "swift",   "steady",   "scarlet",
    // T
    "timber",    "tidal",   "topaz",   "tidy",     "turbo",
    // U
    "ultra",     "umber",   "upbeat",  "urban",    "utmost",
    // V
    "velvet",    "vivid",   "valiant", "vernal",   "vortex",
    // W
    "wild",      "winter",  "witty",   "woven",    "warm",
    // X
    "xenon",     "xeric",   "xylem",   "xyloid",   "xanthic",
    // Y
    "yellow",    "young",   "yonder",  "yielding", "yule",
    // Z
    "zephyr",    "zesty",   "zinc",    "zenith",   "zippy",
};

/// Exact 130 curated lowercase nouns (5 per letter A..Z; `locust` at L, `maggot` at M).
pub const NOUNS = [NOUNS_COUNT][]const u8{
    // A
    "albatross", "alpaca",  "anchor",  "ant",     "anvil",
    // B
    "badger",    "beacon",  "bee",     "beetle",  "bison",
    // C
    "camel",     "canyon",  "cedar",   "cobra",   "crane",
    // D
    "dingo",     "dolphin", "dragon",  "drake",   "dune",
    // E
    "eagle",     "echidna", "egret",   "elk",     "ermine",
    // F
    "falcon",    "ferret",  "finch",   "fjord",   "fox",
    // G
    "gecko",     "geyser",  "gibbon",  "glacier", "gull",
    // H
    "harbor",    "hawk",    "heron",   "hornet",  "husky",
    // I
    "ibex",      "ibis",    "iguana",  "impala",  "island",
    // J
    "jackal",    "jaguar",  "jay",     "jelly",   "juniper",
    // K
    "kestrel",   "kiwi",    "koala",   "koi",     "komodo",
    // L
    "lemur",     "leopard", "llama",   "locust",  "lynx",
    // M
    "maggot",    "magpie",  "manta",   "marmot",  "mink",
    // N
    "narwhal",   "newt",    "nebula",  "nest",    "numbat",
    // O
    "ocelot",    "octopus", "orca",    "osprey",  "otter",
    // P
    "panda",     "panther", "pelican", "pike",    "puffin",
    // Q
    "quail",     "quasar",  "quiver",  "quokka",  "quoll",
    // R
    "rabbit",    "raccoon", "raven",   "reef",    "robin",
    // S
    "salmon",    "seal",    "shark",   "sparrow", "squid",
    // T
    "tapir",     "tern",    "tiger",   "toucan",  "turtle",
    // U
    "urchin",    "unicorn", "upland",  "urial",   "umbra",
    // V
    "viper",     "vole",    "vulture", "valley",  "vessel",
    // W
    "walrus",    "wasp",    "weasel",  "whale",   "wren",
    // X
    "xerus",     "xiphos",  "xolo",    "xenops",  "xenia",
    // Y
    "yak",       "yarrow",  "yeti",    "yew",     "yucca",
    // Z
    "zebra",     "zebu",    "zealot",  "zircon",  "zorilla",
};

/// Words reserved for board broadcasts or special roles — never allowed in the word tables
/// and rejected as explicit worker names.
pub const RESERVED_WORDS = [_][]const u8{
    "all",
    "coordinator",
    "user",
    "only",
    "actives",
    "idlers",
    "ended",
};

/// Full reserved agent identifiers (including hyphenated broadcast groups and bulk selectors).
pub const RESERVED_AGENT_NAMES = [_][]const u8{
    "all",
    "coordinator",
    "user",
    "only",
    "actives",
    "idlers",
    "only-actives",
    "only-idlers",
    "ended",
};

fn comptimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        if (ca != cb) return false;
    }
    return true;
}

fn comptimeValidWord(w: []const u8) bool {
    if (w.len < 3 or w.len > 10) return false;
    for (w) |c| {
        if (c < 'a' or c > 'z') return false;
    }
    return true;
}

comptime {
    @setEvalBranchQuota(2_000_000);
    if (ADJECTIVES.len != 130 or NOUNS.len != 130 or TOTAL_WORDS != 260) {
        @compileError("namer dictionary must contain exactly 130 adjectives + 130 nouns = 260 words");
    }

    var all_words: [TOTAL_WORDS][]const u8 = undefined;
    var max_adj_len: usize = 0;
    var max_noun_len: usize = 0;

    for (ADJECTIVES, 0..) |w, i| {
        if (!comptimeValidWord(w)) @compileError("adjective violates ^[a-z]{3,10}$: " ++ w);
        const expected_letter: u8 = 'a' + @as(u8, @intCast(i / WORDS_PER_LETTER));
        if (w[0] != expected_letter) @compileError("adjective letter bucket mismatch: " ++ w);
        for (RESERVED_WORDS) |r| {
            if (comptimeEql(w, r)) @compileError("adjective is a reserved word: " ++ w);
        }
        if (w.len > max_adj_len) max_adj_len = w.len;
        all_words[i] = w;
    }

    for (NOUNS, 0..) |w, i| {
        if (!comptimeValidWord(w)) @compileError("noun violates ^[a-z]{3,10}$: " ++ w);
        const expected_letter: u8 = 'a' + @as(u8, @intCast(i / WORDS_PER_LETTER));
        if (w[0] != expected_letter) @compileError("noun letter bucket mismatch: " ++ w);
        for (RESERVED_WORDS) |r| {
            if (comptimeEql(w, r)) @compileError("noun is a reserved word: " ++ w);
        }
        if (w.len > max_noun_len) max_noun_len = w.len;
        all_words[ADJECTIVES_COUNT + i] = w;
    }

    // Zero duplicates across all 260 words (within adjectives, within nouns, and across both).
    for (all_words, 0..) |w, i| {
        for (all_words[i + 1 ..]) |other| {
            if (comptimeEql(w, other)) @compileError("duplicate word in namer dictionary: " ++ w);
        }
    }

    // Max `<adj>-<noun>-<MAX_AUTO_SEQ>` (12 digits) must fit within `MAX_AGENT_NAME_BYTES` (32)
    // so every one of the 16,900 pairs always formats cleanly for any auto-seq in `1..=MAX_AUTO_SEQ`.
    if (max_adj_len + 1 + max_noun_len + 1 + 12 > MAX_AGENT_NAME_BYTES) {
        @compileError("longest <adj>-<noun>-999999999999 exceeds MAX_AGENT_NAME_BYTES");
    }
}

/// Fixed-capacity stack value for a validated agent name (zero heap allocation).
pub const Name = struct {
    buf: [MAX_AGENT_NAME_BYTES]u8 = undefined,
    len: u8 = 0,

    pub fn slice(self: *const Name) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn fromSlice(s: []const u8) error{NameTooLong}!Name {
        if (s.len > MAX_AGENT_NAME_BYTES) return error.NameTooLong;
        var out: Name = .{ .len = @intCast(s.len) };
        @memcpy(out.buf[0..s.len], s);
        return out;
    }
};

pub const ReserveError = error{
    InvalidName,
    ReservedName,
    NameTaken,
    NameExhausted,
    OutOfMemory,
};

/// Returns true when `name` matches any reserved broadcast target or system role (case-insensitive).
pub fn isReservedName(name: []const u8) bool {
    for (RESERVED_AGENT_NAMES) |r| {
        if (std.ascii.eqlIgnoreCase(name, r)) return true;
    }
    return false;
}

/// Returns true when `name` is a valid non-reserved worker identifier accepted by the board.
pub fn isValidAgentName(name: []const u8) bool {
    return mcp_board.isValidName(name) and !isReservedName(name);
}

/// Formats `<ADJECTIVES[adj_idx]>-<NOUNS[noun_idx]>-<seq>` into a bounded `Name`.
pub fn formatPair(adj_idx: usize, noun_idx: usize, seq: u64) error{NameTooLong}!Name {
    const adj = ADJECTIVES[adj_idx % ADJECTIVES_COUNT];
    const noun = NOUNS[noun_idx % NOUNS_COUNT];
    var out: Name = .{};
    const written = std.fmt.bufPrint(&out.buf, "{s}-{s}-{d}", .{ adj, noun, seq }) catch return error.NameTooLong;
    out.len = @intCast(written.len);
    return out;
}

/// Extracts a positive trailing `-<digits>` sequence suffix (e.g. `"honey-bee-42"` -> `42`),
/// or null if the name does not end with a decimal suffix.
pub fn parseTrailingSeq(name: []const u8) ?u64 {
    const dash = std.mem.lastIndexOfScalar(u8, name, '-') orelse return null;
    if (dash == 0 or dash + 1 >= name.len) return null;
    const tail = name[dash + 1 ..];
    for (tail) |c| {
        if (c < '0' or c > '9') return null;
    }
    const n = std.fmt.parseInt(u64, tail, 10) catch return null;
    return if (n > 0) n else null;
}

fn mix64(x_in: u64) u64 {
    var x = x_in +% 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

const PairIdx = struct {
    adj_idx: usize,
    noun_idx: usize,
};

const PreviewPair = struct {
    seq: u64,
    adj_idx: usize,
    noun_idx: usize,
};

fn neverTaken(_: void, _: []const u8) bool {
    return false;
}

/// Thread-safe session auto-namer.
///
/// Maintains a monotonic counter (`1, 2, 3, ...`) and the set of all names ever reserved in this
/// session so killed workers' names and sequence numbers are never reused.
pub const SessionNamer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    seed: u64,
    next_seq: u64 = 1,
    draw_counter: u64 = 0,
    pending_preview: ?PreviewPair = null,
    used_names: std.StringHashMapUnmanaged(void) = .empty,

    /// Initializes a session namer seeded from the host clock + stack address entropy.
    pub fn init(allocator: std.mem.Allocator, io: std.Io) SessionNamer {
        const ts = std.Io.Clock.real.now(io).nanoseconds;
        const raw: u64 = @bitCast(@as(i64, @truncate(ts)));
        const addr: u64 = @intFromPtr(allocator.ptr);
        return initWithSeed(allocator, io, mix64(raw ^ mix64(addr)));
    }

    /// Initializes a deterministic session namer (for unit tests).
    pub fn initWithSeed(allocator: std.mem.Allocator, io: std.Io, seed: u64) SessionNamer {
        return .{
            .allocator = allocator,
            .io = io,
            .seed = if (seed == 0) 0x51a7_c0de_2601_1001 else seed,
        };
    }

    pub fn deinit(self: *SessionNamer) void {
        var it = self.used_names.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.used_names.deinit(self.allocator);
    }

    /// Returns the next monotonic sequence number without consuming it.
    pub fn nextSeq(self: *SessionNamer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.next_seq;
    }

    /// Returns true if `name` has already been reserved in this session (active or killed).
    pub fn wasSpawned(self: *SessionNamer, name: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.used_names.contains(name);
    }

    /// Non-consuming preview of the next auto-generated `<adj>-<noun>-<seq>` name.
    /// Repeated calls reroll the `<adj>-<noun>` pair without advancing `next_seq`.
    pub fn suggest(self: *SessionNamer) Name {
        return self.suggestWithCheck({}, neverTaken);
    }

    /// Non-consuming preview that also avoids names currently reported taken by `is_taken`.
    /// Always returns a valid non-empty `Name` without mutating `next_seq`.
    /// Note: `is_taken` runs while `SessionNamer.mutex` is held; do not re-enter `SessionNamer`.
    pub fn suggestWithCheck(
        self: *SessionNamer,
        ctx: anytype,
        comptime is_taken: fn (@TypeOf(ctx), []const u8) bool,
    ) Name {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const base_seq: u64 = if (self.next_seq >= 1 and self.next_seq <= MAX_AUTO_SEQ)
            self.next_seq
        else
            MAX_AUTO_SEQ;

        var attempts: usize = 0;
        while (attempts < 64) : (attempts += 1) {
            const pair = self.drawPairLocked();
            const cand = formatPair(pair.adj_idx, pair.noun_idx, base_seq) catch continue;
            if (self.used_names.contains(cand.slice()) or is_taken(ctx, cand.slice())) continue;
            self.pending_preview = if (base_seq == self.next_seq) .{
                .seq = self.next_seq,
                .adj_idx = pair.adj_idx,
                .noun_idx = pair.noun_idx,
            } else null;
            return cand;
        }

        // All 64 pairs at `base_seq` collided: clear any stale preview and probe ahead locally
        // without mutating `self.next_seq`.
        self.pending_preview = null;
        var cand_seq = base_seq;
        var step: usize = 0;
        while (step < 64 and cand_seq < MAX_AUTO_SEQ) : (step += 1) {
            cand_seq += 1;
            const pair = self.drawPairLocked();
            const cand = formatPair(pair.adj_idx, pair.noun_idx, cand_seq) catch continue;
            if (!self.used_names.contains(cand.slice()) and !is_taken(ctx, cand.slice())) {
                return cand;
            }
        }

        // Guaranteed non-empty valid fallback (comptime asserts all pairs at <= MAX_AUTO_SEQ fit <= 32 bytes).
        const fallback = self.drawPairLocked();
        return formatPair(fallback.adj_idx, fallback.noun_idx, base_seq) catch unreachable;
    }

    /// Convenience wrapper for `reserve` with no external active-worker predicate.
    pub fn reserveNext(self: *SessionNamer, requested: ?[]const u8) ReserveError!Name {
        return self.reserve(requested, {}, neverTaken);
    }

    /// Atomically reserves a collision-free worker name and advances the monotonic sequence counter.
    ///
    /// - If `requested` is non-empty: validates it is a legal, non-reserved agent name that is not
    ///   already active (`is_taken`) or previously spawned in this session. If it carries a trailing
    ///   `-<N>` numeric suffix in `next_seq ..< MAX_AUTO_SEQ`, advances `next_seq` past `N` so no
    ///   auto-generated sequence number ever reuses it. Suffixes `>= MAX_AUTO_SEQ` remain tracked in
    ///   `used_names` without poisoning `next_seq`.
    /// - If `requested` is null or empty: reserves the pending preview (if unused for `next_seq`) or
    ///   draws a fresh `<adj>-<noun>-<seq>`, stepping `seq` forward within `1..=MAX_AUTO_SEQ` to
    ///   guarantee collision freedom against both active and previously spawned names.
    ///
    /// Note: `is_taken` runs while `SessionNamer.mutex` is held; do not re-enter `SessionNamer`.
    pub fn reserve(
        self: *SessionNamer,
        requested: ?[]const u8,
        ctx: anytype,
        comptime is_taken: fn (@TypeOf(ctx), []const u8) bool,
    ) ReserveError!Name {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        if (requested) |req| {
            if (req.len > 0) {
                if (isReservedName(req)) return error.ReservedName;
                if (!mcp_board.isValidName(req)) return error.InvalidName;
                if (self.used_names.contains(req) or is_taken(ctx, req)) return error.NameTaken;

                const name = Name.fromSlice(req) catch return error.InvalidName;
                try self.recordUsedLocked(name.slice());
                if (parseTrailingSeq(req)) |suffix_seq| {
                    if (suffix_seq >= self.next_seq and suffix_seq < MAX_AUTO_SEQ) {
                        self.next_seq = suffix_seq + 1;
                    }
                }
                self.pending_preview = null;
                return name;
            }
        }

        // Auto-generate with monotonic sequence counter within `1..=MAX_AUTO_SEQ`, preferring the
        // most recent unconsumed preview.
        var seq = self.next_seq;
        if (seq == 0 or seq > MAX_AUTO_SEQ) return error.NameExhausted;
        var used_preview = false;
        const max_attempts: usize = 4096;
        var attempt: usize = 0;
        while (attempt < max_attempts) : (attempt += 1) {
            const pair: PairIdx = if (!used_preview and self.pending_preview != null and self.pending_preview.?.seq == seq) blk: {
                used_preview = true;
                break :blk .{ .adj_idx = self.pending_preview.?.adj_idx, .noun_idx = self.pending_preview.?.noun_idx };
            } else self.drawPairLocked();

            if (formatPair(pair.adj_idx, pair.noun_idx, seq)) |cand| {
                if (!self.used_names.contains(cand.slice()) and !is_taken(ctx, cand.slice())) {
                    try self.recordUsedLocked(cand.slice());
                    self.next_seq = seq + 1;
                    self.pending_preview = null;
                    return cand;
                }
            } else |_| {}

            if (seq >= MAX_AUTO_SEQ) return error.NameExhausted;
            seq += 1;
        }
        return error.NameExhausted;
    }

    fn drawPairLocked(self: *SessionNamer) PairIdx {
        self.draw_counter +%= 1;
        // SplitMix64 hash over (seed, draw_counter) gives uniform, non-repeating-in-a-row pairings
        // across all 16,900 combinations without mutating `next_seq`.
        const h = mix64(self.seed ^ (self.draw_counter *% 0x9e3779b97f4a7c15));
        const pair_id: usize = @intCast(h % TOTAL_PAIRINGS);
        return .{
            .adj_idx = pair_id / NOUNS_COUNT,
            .noun_idx = pair_id % NOUNS_COUNT,
        };
    }

    fn recordUsedLocked(self: *SessionNamer, name: []const u8) error{OutOfMemory}!void {
        const owned = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(owned);
        try self.used_names.putNoClobber(self.allocator, owned, {});
    }
};

// ── Unit Tests ──

const testing = std.testing;

test "namer: dictionary has exactly 260 unique words (130 adj + 130 noun), A..Z buckets, and produces signature pairings" {
    try testing.expectEqual(@as(usize, 130), ADJECTIVES.len);
    try testing.expectEqual(@as(usize, 130), NOUNS.len);
    try testing.expectEqual(@as(usize, 260), TOTAL_WORDS);
    try testing.expectEqual(@as(usize, 16_900), TOTAL_PAIRINGS);

    // Verify L/M swap (`locust` at L, `maggot` at M) and signature pairings from spec.
    var lightning_idx: ?usize = null;
    var honey_idx: ?usize = null;
    for (ADJECTIVES, 0..) |w, i| {
        if (std.mem.eql(u8, w, "lightning")) lightning_idx = i;
        if (std.mem.eql(u8, w, "honey")) honey_idx = i;
    }
    var maggot_idx: ?usize = null;
    var locust_idx: ?usize = null;
    var bee_idx: ?usize = null;
    for (NOUNS, 0..) |w, i| {
        if (std.mem.eql(u8, w, "maggot")) maggot_idx = i;
        if (std.mem.eql(u8, w, "locust")) locust_idx = i;
        if (std.mem.eql(u8, w, "bee")) bee_idx = i;
    }
    try testing.expect(lightning_idx != null);
    try testing.expect(honey_idx != null);
    try testing.expect(maggot_idx != null);
    try testing.expect(locust_idx != null);
    try testing.expect(bee_idx != null);

    // Check exact letter buckets: L = index 11 (55..59), M = index 12 (60..64).
    try testing.expectEqual(@as(usize, 11), locust_idx.? / WORDS_PER_LETTER);
    try testing.expectEqual(@as(usize, 12), maggot_idx.? / WORDS_PER_LETTER);

    const lm1 = try formatPair(lightning_idx.?, maggot_idx.?, 1);
    try testing.expectEqualStrings("lightning-maggot-1", lm1.slice());
    try testing.expect(isValidAgentName(lm1.slice()));

    const hb2 = try formatPair(honey_idx.?, bee_idx.?, 2);
    try testing.expectEqualStrings("honey-bee-2", hb2.slice());
    try testing.expect(isValidAgentName(hb2.slice()));

    // Longest possible pairing with 3-digit counter must stay <= MAX_AGENT_NAME_BYTES (32).
    var max_len: usize = 0;
    for (0..ADJECTIVES_COUNT) |a| {
        for (0..NOUNS_COUNT) |n| {
            const len = ADJECTIVES[a].len + 1 + NOUNS[n].len + 1 + 3;
            if (len > max_len) max_len = len;
        }
    }
    try testing.expect(max_len <= MAX_AGENT_NAME_BYTES);
    try testing.expectEqual(@as(usize, 23), max_len); // "lightning-albatross-999"
}

test "namer: suggest is non-consuming and rerolls pairs while keeping monotonic seq" {
    var namer = SessionNamer.initWithSeed(testing.allocator, testing.io, 42);
    defer namer.deinit();

    try testing.expectEqual(@as(u64, 1), namer.nextSeq());
    const s1 = namer.suggest();
    try testing.expectEqual(@as(u64, 1), namer.nextSeq());
    try testing.expect(std.mem.endsWith(u8, s1.slice(), "-1"));
    try testing.expect(!namer.wasSpawned(s1.slice()));

    // Repeated suggest() calls reroll the pairing without burning seq 1.
    const s2 = namer.suggest();
    try testing.expectEqual(@as(u64, 1), namer.nextSeq());
    try testing.expect(std.mem.endsWith(u8, s2.slice(), "-1"));
    try testing.expect(!std.mem.eql(u8, s1.slice(), s2.slice()));

    // Reserving with null consumes the latest suggested name and advances next_seq to 2.
    const r1 = try namer.reserveNext(null);
    try testing.expectEqualStrings(s2.slice(), r1.slice());
    try testing.expectEqual(@as(u64, 2), namer.nextSeq());
    try testing.expect(namer.wasSpawned(r1.slice()));

    // Next suggest() shows seq 2; passing that exact suggestion to reserve() accepts it and advances to 3.
    const s3 = namer.suggest();
    try testing.expect(std.mem.endsWith(u8, s3.slice(), "-2"));
    const r2 = try namer.reserveNext(s3.slice());
    try testing.expectEqualStrings(s3.slice(), r2.slice());
    try testing.expectEqual(@as(u64, 3), namer.nextSeq());
}

test "namer: reserve guarantees collision-free monotonic names and never reuses killed worker numbers" {
    var namer = SessionNamer.initWithSeed(testing.allocator, testing.io, 1337);
    defer namer.deinit();

    // Simulate active workers table that loses killed workers, while SessionNamer still remembers them.
    const ActiveSet = struct {
        active: std.StringHashMapUnmanaged(void) = .empty,
        fn isTaken(self: *@This(), name: []const u8) bool {
            return self.active.contains(name);
        }
    };
    var active = ActiveSet{};
    defer active.active.deinit(testing.allocator);

    const w1 = try namer.reserve(null, &active, ActiveSet.isTaken);
    try active.active.put(testing.allocator, w1.slice(), {});
    try testing.expectEqual(@as(?u64, 1), parseTrailingSeq(w1.slice()));

    // "Kill" w1 (remove from active set): reserving w1 again must still fail, and auto-seq keeps climbing.
    _ = active.active.remove(w1.slice());
    try expectError(error.NameTaken, namer.reserve(w1.slice(), &active, ActiveSet.isTaken));

    const w2 = try namer.reserve(null, &active, ActiveSet.isTaken);
    try testing.expectEqual(@as(?u64, 2), parseTrailingSeq(w2.slice()));

    // Explicit name with higher numeric suffix advances monotonic counter past it.
    const w5 = try namer.reserve("custom-scout-5", &active, ActiveSet.isTaken);
    try testing.expectEqualStrings("custom-scout-5", w5.slice());
    try testing.expectEqual(@as(u64, 6), namer.nextSeq());

    const w6 = try namer.reserve(null, &active, ActiveSet.isTaken);
    try testing.expectEqual(@as(?u64, 6), parseTrailingSeq(w6.slice()));

    // External is_taken collision on seq 7 causes auto-namer to skip cleanly to seq 8.
    const ExternalCollide = struct {
        blocked_seq: u64,
        fn isTaken(self: @This(), name: []const u8) bool {
            return parseTrailingSeq(name) == self.blocked_seq;
        }
    };
    const w8 = try namer.reserve(null, ExternalCollide{ .blocked_seq = 7 }, ExternalCollide.isTaken);
    try testing.expectEqual(@as(?u64, 8), parseTrailingSeq(w8.slice()));
    try testing.expectEqual(@as(u64, 9), namer.nextSeq());

    // Reserved and malformed explicit names are rejected cleanly.
    for ([_][]const u8{ "all", "ALL", "coordinator", "user", "only", "actives", "idlers", "only-actives", "only-idlers", "ended", "ENDED" }) |res| {
        try expectError(error.ReservedName, namer.reserveNext(res));
    }
    for ([_][]const u8{ "UpperCase", "-leading", "bad name", "a/b", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }) |bad| {
        try expectError(error.InvalidName, namer.reserveNext(bad));
    }
}

test "namer: thread-safe concurrent reserve produces unique strictly increasing sequence numbers" {
    var namer = SessionNamer.initWithSeed(testing.allocator, testing.io, 9999);
    defer namer.deinit();

    const n_threads = 4;
    const per_thread = 25;
    var results: [n_threads][per_thread]Name = undefined;

    const Worker = struct {
        fn run(n: *SessionNamer, out: *[per_thread]Name) void {
            for (0..per_thread) |i| {
                _ = n.suggest();
                out[i] = n.reserveNext(null) catch unreachable;
            }
        }
    };

    var threads: [n_threads]std.Thread = undefined;
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, Worker.run, .{ &namer, &results[t] });
    }
    for (threads) |th| th.join();

    const total = n_threads * per_thread;
    try testing.expectEqual(@as(u64, total + 1), namer.nextSeq());

    var seen_names = std.StringHashMap(void).init(testing.allocator);
    defer seen_names.deinit();
    var seen_seqs: [total]bool = @splat(false);

    for (&results) |*row| {
        for (row) |*nm| {
            try testing.expect(isValidAgentName(nm.slice()));
            try testing.expect(!seen_names.contains(nm.slice()));
            try seen_names.put(nm.slice(), {});
            const seq = parseTrailingSeq(nm.slice()).?;
            try testing.expect(seq >= 1 and seq <= total);
            try testing.expect(!seen_seqs[seq - 1]);
            seen_seqs[seq - 1] = true;
        }
    }
}

test "namer: huge explicit suffixes never poison next_seq, MAX_AUTO_SEQ exhaustion is bounded, and all-taken suggest stays valid" {
    var namer = SessionNamer.initWithSeed(testing.allocator, testing.io, 777);
    defer namer.deinit();

    // Huge explicit timestamp suffix (14 digits > MAX_AUTO_SEQ) is accepted & tracked without poisoning next_seq.
    const ts_name = try namer.reserveNext("job-20261210123456");
    try testing.expectEqualStrings("job-20261210123456", ts_name.slice());
    try testing.expectEqual(@as(u64, 1), namer.nextSeq());
    try expectError(error.NameTaken, namer.reserveNext("job-20261210123456"));

    // u64 max suffix (20 digits) also does not poison or saturate next_seq.
    const u64_max_name = try namer.reserveNext("a-18446744073709551615");
    try testing.expectEqualStrings("a-18446744073709551615", u64_max_name.slice());
    try testing.expectEqual(@as(u64, 1), namer.nextSeq());

    // Auto-reserve continues cleanly at seq 1.
    const auto1 = try namer.reserveNext(null);
    try testing.expectEqual(@as(?u64, 1), parseTrailingSeq(auto1.slice()));
    try testing.expectEqual(@as(u64, 2), namer.nextSeq());

    // All-taken suggestWithCheck clears stale pending_preview and always returns a valid non-empty Name without advancing next_seq.
    _ = namer.suggest();
    try testing.expect(namer.pending_preview != null);
    const AlwaysTaken = struct {
        fn check(_: void, _: []const u8) bool {
            return true;
        }
    };
    const preview_all_taken = namer.suggestWithCheck({}, AlwaysTaken.check);
    try testing.expect(preview_all_taken.slice().len > 0);
    try testing.expect(isValidAgentName(preview_all_taken.slice()));
    try testing.expect(namer.pending_preview == null);
    try testing.expectEqual(@as(u64, 2), namer.nextSeq());

    // Explicit suffix at MAX_AUTO_SEQ - 1 advances next_seq to MAX_AUTO_SEQ; one final auto-reserve succeeds,
    // and the following one cleanly returns error.NameExhausted without saturating or spinning.
    const near_cap = try namer.reserveNext("w-999999999998");
    try testing.expectEqualStrings("w-999999999998", near_cap.slice());
    try testing.expectEqual(MAX_AUTO_SEQ, namer.nextSeq());

    const last_auto = try namer.reserveNext(null);
    try testing.expectEqual(@as(?u64, MAX_AUTO_SEQ), parseTrailingSeq(last_auto.slice()));
    try testing.expect(isValidAgentName(last_auto.slice()));
    try expectError(error.NameExhausted, namer.reserveNext(null));
    // Even after exhaustion, suggest() still returns a valid non-empty fallback Name (never len == 0).
    const after_exhaust = namer.suggest();
    try testing.expect(after_exhaust.slice().len > 0);
    try testing.expect(isValidAgentName(after_exhaust.slice()));
}
