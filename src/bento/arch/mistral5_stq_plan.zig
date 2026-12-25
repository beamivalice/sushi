//! Two-matrix PAIR1, in source expert order. Group by (n1, n2, hidden) before
//! permuting router rows. The alive census is required again on JSON import
//! because exls-rate-plan-1 stores rates only.
const std = @import("std");
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
        std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}
const Allocator = std.mem.Allocator;
const schema = "exls-rate-plan-1";

pub const Config = struct {
    latent: u32,
    hidden: u32,
    rates: []const u8,
    custom_rates: [grid.len]u8 = @splat(0),
    custom_rates_len: u8 = 0,
    target_tenths: f64,
    w1_bonus_n: u8 = 8,
    cap: u64,
    floor_max_frac: f64 = 0.30,
    scrub_floor: bool = false,

    pub fn rateList(self: *const Config) []const u8 {
        return if (self.custom_rates_len > 0) self.custom_rates[0..self.custom_rates_len] else self.rates;
    }

    pub fn canonicalFloorMaxFrac(self: *const Config) f64 {
        return if (self.floor_max_frac == 0) 0 else self.floor_max_frac;
    }

    pub fn validate(self: *const Config) !void {
        if (self.custom_rates_len > grid.len) return error.BadRatePalette;
        const r = self.rateList();
        if (r.len < 2 or r.len > grid.len) return error.BadRatePalette;
        var prev: u8 = 0;
        for (r) |n| {
            if (std.mem.indexOfScalar(u8, &grid, n) == null or n <= prev) return error.BadRatePalette;
            prev = n;
        }
        if (!std.math.isFinite(self.floor_max_frac) or self.floor_max_frac < 0 or self.floor_max_frac > 1) return error.InvalidFloorFrac;
        if (!std.math.isFinite(self.target_tenths) or self.target_tenths <= 0 or self.target_tenths > 40) return error.InvalidRateTarget;
        const target_units = self.hundredths() * 16;
        const max_units = @as(u64, r[r.len - 1]) * 100;
        const eff_min = if (self.floor_max_frac == 0) r[1] else r[0];
        const min_units = @as(u64, eff_min) * 100;
        if (target_units > max_units or target_units < min_units or
            (target_units == @as(u64, r[0]) * 100 and self.floor_max_frac < 1.0)) return error.InvalidRateTarget;
    }

    fn minimumIndex(self: *const Config, layer: []const Expert) usize {
        if (!self.scrub_floor) return 0;
        var live: u64 = 0;
        for (layer) |x| live += x.alive;
        const full = layer.len * self.hidden;
        const r = self.rateList();
        if (2 * live <= full) return r.len - 1;
        if (4 * live <= 3 * full) return r.len - 2;
        return 0;
    }

    fn hundredths(self: Config) u64 {
        return @intFromFloat(@round(self.target_tenths * 10));
    }

    fn floorLimit(self: Config, count: usize) usize {
        if (self.floor_max_frac <= 0) return 0;
        if (self.floor_max_frac >= 1) return count;
        const scaled = @as(f64, @floatFromInt(count)) * self.floor_max_frac;
        return @min(count, @as(usize, @intFromFloat(@floor(scaled + 1e-12))));
    }
};

pub const ScrubFloor = enum { auto, on, off };

pub const Options = struct {
    scrub_floor: ScrubFloor = .auto,
    // Fractional tenths retain e.g. 2.25 bpw. Budget arithmetic uses hundredths.
    target_tenths: f64 = 20,
    w1_bonus_n: u8 = 8,
    rates_buf: [grid.len]u8 = @splat(0),
    rates_len: u8 = 0,
    floor_max_frac: ?f64 = null,

    pub fn setRates(self: *Options, slice: []const u8) !void {
        if (slice.len < 2 or slice.len > grid.len) return error.BadRatePalette;
        var tmp: [grid.len]u8 = @splat(0);
        var prev: u8 = 0;
        for (slice, 0..) |n, i| {
            if (std.mem.indexOfScalar(u8, &grid, n) == null or n <= prev) return error.BadRatePalette;
            tmp[i] = n;
            prev = n;
        }
        self.rates_buf = tmp;
        self.rates_len = @intCast(slice.len);
    }

    pub fn config(self: Options, flash: bool) Config {
        const flash24 = flash and self.target_tenths == 24;
        var cfg = if (flash24) Recipe.flash24.config() else if (flash) Recipe.flash20.config() else Recipe.nano20.config();
        if (self.scrub_floor != .auto) cfg.scrub_floor = self.scrub_floor == .on;
        cfg.w1_bonus_n = self.w1_bonus_n;
        cfg.target_tenths = self.target_tenths;
        if (self.floor_max_frac) |f| cfg.floor_max_frac = if (f == 0) 0 else f;
        if (!flash24 and self.target_tenths > 20) {
            cfg.rates = &.{ 28, 32, 36, 40, 44, 48, 56, 64 };
            // Keep the original fixed allowance and fund the extra bits on
            // both full-width projections, even before pruning is known.
            const weights = @as(u64, cfg.latent) * cfg.hidden * 2 * 512 * @as(u64, if (flash) 36 else 28);
            cfg.cap += weights * (cfg.hundredths() - 200) / 800;
        }
        if (self.rates_len > 0) {
            cfg.custom_rates = self.rates_buf;
            cfg.custom_rates_len = self.rates_len;
        }
        return cfg;
    }
};

pub const Recipe = enum {
    nano20,
    nano35,
    nano24,
    flash20,
    flash24,

    pub fn config(self: Recipe) Config {
        return switch (self) {
            .nano20 => .{ .latent = 768, .hidden = 4096, .rates = &.{ 28, 32, 40, 44 }, .target_tenths = 20, .cap = 32_000_000_000 },
            .nano35 => .{ .latent = 768, .hidden = 4096, .rates = &.{ 48, 56, 64 }, .target_tenths = 35, .cap = 48_000_000_000 },
            .nano24 => .{ .latent = 768, .hidden = 4096, .rates = &.{ 32, 36, 40, 48 }, .target_tenths = 24, .cap = 35_000_000_000 },
            .flash24 => .{ .latent = 1536, .hidden = 7168, .rates = &.{ 32, 36, 42, 48 }, .target_tenths = 24, .cap = 120_000_000_000, .scrub_floor = true },
            .flash20 => .{ .latent = 1536, .hidden = 7168, .rates = &.{ 28, 32, 36, 40, 48 }, .target_tenths = 20, .cap = 109_000_000_000 },
        };
    }
};

/// Resident bytes from the dense tensor census, including quantization
/// metadata. Count a tied embedding once. Include any retained padding in other.
pub const Fixed = struct {
    trunk: u64 = 0,
    vision: u64 = 0,
    embedding_head: u64 = 0,
    other: u64 = 0,

    pub fn total(self: Fixed) !u64 {
        var sum: u64 = 0;
        for ([_]u64{ self.trunk, self.vision, self.embedding_head, self.other }) |n| sum = try std.math.add(u64, sum, n);
        return sum;
    }
};

pub const Expert = struct { alive: u32, fisher: f32 };
pub const grid = [_]u8{ 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64 };

pub const Entry = struct {
    hidden: u32,
    n1: u8,
    n2: u8,

    fn mean(self: Entry) u8 {
        return (self.n1 + self.n2) / 2;
    }

    // Only consider pairs with the original sum. Independent clamping
    // could silently increase the bill at the W2 floor.
    pub fn split(hidden: u32, n: u8, bonus: u8) Entry {
        return nearest(hidden, n, bonus, true, &grid);
    }

    fn nearest(hidden: u32, n: u8, bonus: u8, round_up: bool, allowed: []const u8) Entry {
        var best = Entry{ .hidden = hidden, .n1 = n, .n2 = n };
        var distance = bonus;
        for (allowed[1..]) |up| {
            if (up <= n or up + 24 > 2 * n) continue;
            const down = 2 * n - up;
            if (std.mem.indexOfScalar(u8, allowed, down) == null) continue;
            const diff = @abs(@as(i16, up - down) - bonus);
            if (diff < distance or (round_up and diff == distance)) {
                best.n1 = up;
                best.n2 = down;
                distance = @intCast(diff);
            }
        }
        return best;
    }
};

/// Stored router row -> source expert id for one layer. Each contiguous
/// run of equal (n1, n2, hidden) is one rectangular pair-major bank.
pub fn permutation(entries: []const Entry, ids: []u32) !void {
    if (entries.len == 0 or entries.len > 512 or entries.len != ids.len) return error.InvalidGeometry;
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    std.mem.sortUnstable(u32, ids, entries, struct {
        fn before(row: []const Entry, i: u32, j: u32) bool {
            const x = row[i];
            const y = row[j];
            if (x.n1 != y.n1) return x.n1 > y.n1;
            if (x.n2 != y.n2) return x.n2 > y.n2;
            if (x.hidden != y.hidden) return x.hidden > y.hidden;
            return i < j;
        }
    }.before);
}

pub const Plan = struct {
    entries: []Entry,
    experts: usize,
    bytes: u64,

    pub fn deinit(self: Plan, a: Allocator) void {
        a.free(self.entries);
    }

    /// gate_up is Bento's input projection field.
    pub fn emit(self: Plan, a: Allocator, layers: []const u32) ![]u8 {
        try checkLayers(layers, self.entries.len / self.experts);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(a);
        try buf.print(a, "{{\"format\":\"{s}\",\"experts\":{d},\"layers\":{{", .{ schema, self.experts });
        for (layers, 0..) |l, i| {
            if (i != 0) try buf.append(a, ',');
            try buf.print(a, "\"{d}\":{{\"gate_up\":[", .{l});
            for (0..2) |projection| {
                if (projection == 1) try buf.appendSlice(a, "],\"down\":[");
                for (self.entries[i * self.experts ..][0..self.experts], 0..) |e, j| {
                    if (j != 0) try buf.append(a, ',');
                    try buf.print(a, "{d}", .{@as(f64, @floatFromInt(if (projection == 0) e.n1 else e.n2)) / 16});
                }
            }
            try buf.appendSlice(a, "]}");
        }
        try buf.appendSlice(a, "}}");
        return buf.toOwnedSlice(a);
    }
};

fn checkLayers(layers: []const u32, count: usize) !void {
    if (layers.len != count) return error.RatePlanInvalid;
    for (layers, 0..) |l, i| if (std.mem.indexOfScalar(u32, layers[0..i], l) != null) return error.RatePlanInvalid;
}

fn init(a: Allocator, cfg: Config, inputs: []const Expert, experts: usize, fixed: Fixed) !Plan {
    try cfg.validate();
    if (experts == 0 or experts > 512 or inputs.len == 0 or inputs.len % experts != 0 or inputs.len / experts > 256) return error.InvalidGeometry;
    var bytes = try fixed.total();
    if (bytes > cfg.cap) return error.OverBudget;
    const entries = try a.alloc(Entry, inputs.len);
    errdefer a.free(entries);
    const r = cfg.rateList();
    for (inputs, entries) |x, *e| {
        if (x.alive > cfg.hidden or !std.math.isFinite(x.fisher) or x.fisher < 0) return error.InvalidExpert;
        e.* = .{ .hidden = std.mem.alignForward(u32, @max(1, x.alive), 128), .n1 = r[1], .n2 = r[1] };
        bytes += 4 * (cfg.latent + e.hidden);
    }
    return .{ .entries = entries, .experts = experts, .bytes = bytes };
}

// 2 * latent * hidden * (n / 16) / 8 bytes. Charge the padded width,
// including every zero lane that the consumer must read.
fn unit(cfg: Config, e: Entry) u64 {
    return @as(u64, cfg.latent) * e.hidden / 64;
}

// Keep rate and memory separate: dead alignment lanes cost RAM but must
// never buy upgrades on surviving neurons.
const Budget = struct {
    bytes: u64,
    live_units: u64,

    fn create(cfg: Config, plan: Plan, inputs: []const Expert) !Budget {
        if (plan.bytes > cfg.cap) return error.OverBudget;
        var live: u64 = 0;
        for (inputs) |x| live += x.alive;
        return .{ .bytes = cfg.cap - plan.bytes, .live_units = live * cfg.hundredths() * 16 / 100 };
    }

    fn take(b: *Budget, cfg: Config, x: Expert, e: Entry, delta: u8) bool {
        const bytes = unit(cfg, e) * delta;
        const live = x.alive * delta;
        if (bytes > b.bytes or live > b.live_units) return false;
        b.bytes -= bytes;
        b.live_units -= live;
        return true;
    }
};

fn finish(cfg: Config, plan: *Plan, inputs: []const Expert) !void {
    var budget = try Budget.create(cfg, plan.*, inputs);
    var floors: usize = 0;
    const r = cfg.rateList();
    for (plan.entries, 0..) |e, i| {
        if (e.mean() == r[0]) floors += 1;
        if ((i + 1) % plan.experts == 0) {
            if (floors > cfg.floorLimit(plan.experts)) return error.FloorCap;
            floors = 0;
        }
        if (!budget.take(cfg, inputs[i], e, e.mean())) return error.OverBudget;
    }
    plan.bytes = cfg.cap - budget.bytes;
}

const Choice = struct {
    id: usize,
    value: f64,
    from: u8,
    to: u8,

    const WidestCtx = struct { entries: []const Entry, inputs: []const Expert };

    fn widest(ctx: WidestCtx, x: Choice, y: Choice) bool {
        const a = ctx.entries[x.id].hidden;
        const b = ctx.entries[y.id].hidden;
        if (a != b) return a > b;
        const la = ctx.inputs[x.id].alive;
        const lb = ctx.inputs[y.id].alive;
        if (la != lb) return la > lb;
        return better({}, x, y);
    }

    fn better(_: void, x: Choice, y: Choice) bool {
        if (x.value != y.value) return x.value > y.value;
        if (x.id != y.id) return x.id < y.id;
        return x.from < y.from;
    }
};

/// Marginal-gain MCKP heuristic. Model distortion per live weight as
/// sqrt(F) * 2^(-2*bpw) to damp outliers. Reserve at most `floor_max_frac` (default 30%) floor
/// choices per layer, then buy upgrades globally in gain/byte order.
pub fn allocate(a: Allocator, recipe: Recipe, inputs: []const Expert, experts: usize, fixed: Fixed) !Plan {
    return allocateConfig(a, recipe.config(), inputs, experts, fixed);
}

pub fn allocateConfig(a: Allocator, cfg: Config, inputs: []const Expert, experts: usize, fixed: Fixed) !Plan {
    var plan = try init(a, cfg, inputs, experts, fixed);
    errdefer plan.deinit(a);
    const r = cfg.rateList();
    const choices = try a.alloc(Choice, inputs.len * (r.len - 1));
    defer a.free(choices);
    // If the low-Fisher floor cannot fit, the widest floor gives the
    // smallest possible byte bill under the per-layer count constraint.
    if (!try assign(cfg, plan, inputs, choices, false) and !try assign(cfg, plan, inputs, choices, true)) return error.OverBudget;
    // At half steps, balance ties by live weight so a 0.25 gap does
    // not round to 0.50 across the whole model.
    var excess: i64 = 0;
    for (plan.entries, inputs) |*e, x| {
        e.* = Entry.nearest(e.hidden, e.mean(), cfg.w1_bonus_n, excess <= 0, &grid);
        excess += (@as(i64, e.n1) - e.n2 - cfg.w1_bonus_n) * x.alive;
    }
    try finish(cfg, &plan, inputs);
    return plan;
}

fn assign(cfg: Config, plan: Plan, inputs: []const Expert, choices: []Choice, widest_first: bool) !bool {
    var budget = try Budget.create(cfg, plan, inputs);
    const experts = plan.experts;
    var count: usize = 0;
    var order: [512]Choice = undefined;
    for (0..inputs.len / experts) |layer| {
        const minimum = cfg.minimumIndex(inputs[layer * experts ..][0..experts]);
        for (order[0..experts], 0..) |*o, j| {
            const id = layer * experts + j;
            const x = inputs[id];
            const density = @sqrt(@as(f64, x.fisher)) * @as(f64, @floatFromInt(x.alive)) / @as(f64, @floatFromInt(plan.entries[id].hidden));
            o.* = .{ .id = id, .value = -density, .from = 0, .to = 0 };
        }
        if (widest_first)
            std.mem.sortUnstable(Choice, order[0..experts], Choice.WidestCtx{ .entries = plan.entries, .inputs = inputs }, Choice.widest)
        else
            std.mem.sortUnstable(Choice, order[0..experts], {}, Choice.better);
        const r = cfg.rateList();
        for (order[0..experts], 0..) |o, j| {
            const e = &plan.entries[o.id];
            const start = @max(minimum, @as(usize, @intFromBool(j >= cfg.floorLimit(experts))));
            e.n1 = r[start];
            e.n2 = e.n1;
            if (!budget.take(cfg, inputs[o.id], e.*, e.mean())) return false;
            if (inputs[o.id].alive == 0) continue;
            for (start..r.len - 1) |k| {
                const lo = r[k];
                const hi = r[k + 1];
                const gain = @exp2(-@as(f64, @floatFromInt(lo)) / 8) - @exp2(-@as(f64, @floatFromInt(hi)) / 8);
                choices[count] = .{ .id = o.id, .value = -o.value * gain / @as(f64, @floatFromInt(hi - lo)), .from = lo, .to = hi };
                count += 1;
            }
        }
    }
    std.mem.sortUnstable(Choice, choices[0..count], {}, Choice.better);
    for (choices[0..count]) |c| {
        const e = &plan.entries[c.id];
        if (e.mean() != c.from or !budget.take(cfg, inputs[c.id], e.*, c.to - c.from)) continue;
        e.n1 = c.to;
        e.n2 = c.to;
    }
    return true;
}

fn rate(v: std.json.Value, rates: []const u8) !u8 {
    const f: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => return error.RatePlanInvalid,
    };
    for (rates) |n| if (f * 16 == @as(f64, @floatFromInt(n))) return n;
    return error.RatePlanInvalid;
}

pub fn parse(a: Allocator, recipe: Recipe, text: []const u8, layers: []const u32, inputs: []const Expert, experts: usize, fixed: Fixed) !Plan {
    const cfg = recipe.config();
    var plan = try init(a, cfg, inputs, experts, fixed);
    errdefer plan.deinit(a);
    try checkLayers(layers, inputs.len / experts);
    const parsed = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return error.RatePlanInvalid;
    defer parsed.deinit();
    if (parsed.value != .object) return error.RatePlanInvalid;
    const root = parsed.value.object;
    const fmt = root.get("format") orelse return error.RatePlanInvalid;
    if (fmt != .string or !std.mem.eql(u8, fmt.string, schema)) return error.RatePlanInvalid;
    if (root.get("experts")) |e| if (e != .integer or e.integer != experts) return error.RatePlanInvalid;
    const rows = root.get("layers") orelse return error.RatePlanInvalid;
    if (rows != .object or rows.object.count() != layers.len) return error.RatePlanInvalid;
    for (layers, 0..) |layer, i| {
        var buf: [10]u8 = undefined;
        const row = rows.object.get(try std.fmt.bufPrint(&buf, "{d}", .{layer})) orelse return error.RatePlanInvalid;
        if (row != .object) return error.RatePlanInvalid;
        const w1 = row.object.get("gate_up") orelse return error.RatePlanInvalid;
        const w2 = row.object.get("down") orelse return error.RatePlanInvalid;
        if (w1 != .array or w2 != .array or w1.array.items.len != experts or w2.array.items.len != experts) return error.RatePlanInvalid;
        const minimum = cfg.minimumIndex(inputs[i * experts ..][0..experts]);
        for (w1.array.items, w2.array.items, plan.entries[i * experts ..][0..experts]) |x, y, *e| {
            e.n1 = try rate(x, &grid);
            e.n2 = try rate(y, &grid);
            if (e.n1 < e.n2 or std.mem.indexOfScalar(u8, cfg.rateList()[minimum..], e.mean()) == null) return error.RatePlanInvalid;
        }
    }
    try finish(cfg, &plan, inputs);
    return plan;
}

test "M5 PAIR1 recipes bill both matrices, signs and fast8 within decimal caps" {
    const a = std.testing.allocator;
    for ([_]Recipe{ .nano35, .nano24, .flash20 }) |recipe| {
        const flash = recipe == .flash20;
        const layers: usize = if (flash) 36 else 28;
        const inputs = try a.alloc(Expert, layers * 512);
        defer a.free(inputs);
        const h: u32 = if (flash) 6528 else 4096;
        for (inputs, 0..) |*e, i| e.* = .{ .alive = h - @as(u32, @intCast(i % 2)), .fisher = @floatFromInt(i % 512) };
        // Synthetic census including all fast8 scales and non-expert tensors.
        const fixed: Fixed = .{ .trunk = if (flash) 12_000_000_000 else 5_000_000_000, .vision = 1_500_000_000, .embedding_head = if (flash) 1_500_000_000 else 700_000_000 };
        var plan = try allocate(a, recipe, inputs, 512, fixed);
        defer plan.deinit(a);
        const cfg = recipe.config();
        var exact = try fixed.total();
        var units: u64 = 0;
        var alive: u64 = 0;
        for (plan.entries, 0..) |e, i| {
            try std.testing.expectEqual(h, e.hidden);
            try std.testing.expect(std.mem.indexOfScalar(u8, cfg.rates, e.mean()) != null);
            exact += @as(u64, cfg.latent) * h * (e.n1 + e.n2) / 128 + 4 * (h + cfg.latent);
            units += e.mean() * inputs[i].alive;
            alive += inputs[i].alive;
            if (i % 512 == 511) {
                var floor: usize = 0;
                for (plan.entries[i - 511 .. i + 1]) |v| floor += @intFromBool(v.mean() == cfg.rates[0]);
                try std.testing.expect(floor * 10 <= 512 * 3);
            }
        }
        try std.testing.expectEqual(exact, plan.bytes);
        try std.testing.expect(exact <= cfg.cap);
        const target = alive * cfg.hundredths() * 16 / 100;
        try std.testing.expect(units <= target and target - units < 8 * h);
    }
}

test "M5 PAIR1 aligned pruning, Fisher order, budget refusal and Bento round trip" {
    const a = std.testing.allocator;
    var inputs: [10]Expert = @splat(.{ .alive = 129, .fisher = 1 });
    inputs[0].fisher = 0;
    inputs[9].fisher = 100;
    var plan = try allocate(a, .nano24, &inputs, 10, .{});
    defer plan.deinit(a);
    try std.testing.expect(plan.entries[0].mean() < plan.entries[9].mean());
    try std.testing.expectEqual(256, plan.entries[0].hidden);
    const json = try plan.emit(a, &.{7});
    defer a.free(json);
    var copy = try parse(a, .nano24, json, &.{7}, &inputs, 10, .{});
    defer copy.deinit(a);
    try std.testing.expectEqualSlices(Entry, plan.entries, copy.entries);
    try expectError(error.OverBudget, allocate(a, .nano24, &inputs, 10, .{ .trunk = 35_000_000_000 }));
    inputs[1].fisher = std.math.nan(f32);
    try expectError(error.InvalidExpert, allocate(a, .nano24, &inputs, 10, .{}));
}

test "M5 PAIR1 Flash rate applies to live neurons, not padded zeros" {
    const a = std.testing.allocator;
    var census: [10]Expert = @splat(.{ .alive = 128, .fisher = 1 });
    for (census[0..3]) |*v| v.* = .{ .alive = 1, .fisher = 0 };
    const json =
        \\{"format":"exls-rate-plan-1","layers":{"4":{
        \\ "gate_up":[1.75,1.75,1.75,2,2,2,2,2,2,2.5],
        \\ "down":[1.75,1.75,1.75,2,2,2,2,2,2,2.5]}}}
    ;
    try expectError(error.OverBudget, parse(a, .flash20, json, &.{4}, &census, 10, .{}));
    const plan = try allocate(a, .flash20, &census, 10, .{});
    defer plan.deinit(a);
    var live: u64 = 0;
    for (plan.entries, census) |e, x| live += x.alive * e.mean();
    try std.testing.expect(live <= (7 * 128 + 3) * 32);
}

test "M5 PAIR1 import rejects floor dumping and off-recipe means" {
    const a = std.testing.allocator;
    const census: [2]Expert = @splat(.{ .alive = 128, .fisher = 1 });
    try expectError(error.FloorCap, parse(a, .nano35,
        \\{"format":"exls-rate-plan-1","layers":{"0":{"gate_up":[3,4],"down":[3,4]}}}
    , &.{0}, &census, 2, .{}));
    try expectError(error.RatePlanInvalid, parse(a, .nano35,
        \\{"format":"exls-rate-plan-1","layers":{"0":{"gate_up":[3.5,3.5],"down":[3,4]}}}
    , &.{0}, &census, 2, .{}));
}

test "M5 PAIR1 constrained memory can require flooring a wider expert" {
    const a = std.testing.allocator;
    var census: [4]Expert = @splat(.{ .alive = 128, .fisher = 1 });
    census[1] = .{ .alive = 4096, .fisher = 9 };
    const bytes = 4 * (4 * 768 + 3 * 128 + 4096) + 12 * (3 * 128 * 36 + 4096 * 32);
    const plan = try allocate(a, .nano24, &census, 4, .{ .other = 35_000_000_000 - bytes });
    defer plan.deinit(a);
    try std.testing.expectEqual(32, plan.entries[1].mean());
    try std.testing.expectEqual(35_000_000_000, plan.bytes);
}

test "M5 PAIR1 pack permutation separates hidden widths within a rate" {
    const entries = [_]Entry{
        .{ .hidden = 256, .n1 = 36, .n2 = 36 }, .{ .hidden = 128, .n1 = 40, .n2 = 40 },
        .{ .hidden = 384, .n1 = 36, .n2 = 36 }, .{ .hidden = 256, .n1 = 36, .n2 = 36 },
        .{ .hidden = 512, .n1 = 36, .n2 = 28 },
    };
    var ids: [5]u32 = undefined;
    try permutation(&entries, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 0, 3, 4 }, &ids);
}

test "M5 PAIR1 Nano20 neutral dead expert and floor limit" {
    const cfg = Recipe.nano20.config();
    try std.testing.expectEqualSlices(u8, &.{ 28, 32, 40, 44 }, cfg.rates);
    try std.testing.expectEqual(0.30, cfg.floor_max_frac);
    var inputs: [10]Expert = @splat(.{ .alive = 129, .fisher = 1 });
    inputs[0].alive = 0;
    inputs[9].fisher = 100;
    const p = try allocate(std.testing.allocator, .nano20, &inputs, 10, .{});
    defer p.deinit(std.testing.allocator);
    try std.testing.expectEqual(128, p.entries[0].hidden);
    var floors: usize = 0;
    for (p.entries) |e| floors += @intFromBool(e.mean() == 28);
    try std.testing.expect(floors <= 3);
}

test "M5 PAIR1 dead expert cannot buy free rate upgrades" {
    const p = try allocate(std.testing.allocator, .nano20, &.{ .{ .alive = 0, .fisher = 0 }, .{ .alive = 256, .fisher = 1 } }, 2, .{});
    defer p.deinit(std.testing.allocator);
    try std.testing.expectEqual(32, p.entries[0].mean());
}

test "M5 PAIR1 default split preserves base rate across both projections" {
    const p = try allocate(std.testing.allocator, .nano20, &.{.{ .alive = 128, .fisher = 1 }}, 1, .{});
    defer p.deinit(std.testing.allocator);
    try std.testing.expectEqual(36, p.entries[0].n1);
    try std.testing.expectEqual(28, p.entries[0].n2);
}

test "M5 PAIR1 live average and bonus are independent on the rate grid" {
    const census: [20]Expert = @splat(.{ .alive = 128, .fisher = 1 });
    for ([_]f64{ 20, 22, 22.5, 24, 25, 30 }) |target| {
        for ([_]u8{ 0, 4, 8, 16 }) |bonus| {
            const cfg = (Options{ .target_tenths = target, .w1_bonus_n = bonus }).config(false);
            const p = try allocateConfig(std.testing.allocator, cfg, &census, census.len, .{});
            defer p.deinit(std.testing.allocator);
            var sum: usize = 0;
            var gap: usize = 0;
            var floors: usize = 0;
            for (p.entries) |e| {
                try std.testing.expect(std.mem.indexOfScalar(u8, grid[1..], e.n1) != null);
                try std.testing.expect(std.mem.indexOfScalar(u8, &grid, e.n2) != null);
                sum += e.n1 + e.n2;
                gap += e.n1 - e.n2;
                floors += @intFromBool(e.mean() == 28);
                if (bonus == 0) try std.testing.expectEqual(e.n1, e.n2);
            }
            try std.testing.expect(floors <= 6);
            try std.testing.expectEqual(cfg.hundredths() * 32 * census.len / 100, sum);
            if (target == 20 and bonus == 4) try std.testing.expectEqual(80, gap);
        }
    }
    try std.testing.expectEqual(Entry{ .hidden = 128, .n1 = 40, .n2 = 24 }, Entry.split(128, 32, 16));
    try std.testing.expectEqual(Entry{ .hidden = 128, .n1 = 32, .n2 = 24 }, Entry.split(128, 28, 16));
}

test "M5 PAIR1 Flash 2.4 reserves scrubbed layers before Fisher upgrades" {
    const t = std.testing;
    const cfg = (Options{ .target_tenths = 24 }).config(true);
    try t.expectEqualSlices(u8, &.{ 32, 36, 42, 48 }, cfg.rates);
    try t.expectEqual(120_000_000_000, cfg.cap);
    for (cfg.rates, [_]u8{ 36, 40, 46, 52 }, [_]u8{ 28, 32, 38, 44 }) |n, up, down|
        try t.expectEqual(Entry{ .hidden = 7168, .n1 = up, .n2 = down }, Entry.split(7168, n, 8));

    const inputs = try t.allocator.alloc(Expert, 36 * 512);
    defer t.allocator.free(inputs);
    // L5, L12, L16, both inclusive boundaries, then near-full late layers.
    const survivors = [_]u32{ 3154, 2021, 1914, 3584, 4608, 5376 };
    for (inputs, 0..) |*x, i| {
        const layer = i / 512;
        x.* = if (layer < survivors.len)
            .{ .alive = survivors[layer] - 1 + @as(u32, @intCast(i % 2)) * 2, .fisher = 0 }
        else
            .{ .alive = 7120, .fisher = 1 };
    }
    const p = try allocateConfig(t.allocator, cfg, inputs, 512, .{});
    defer p.deinit(t.allocator);
    var bytes: u64 = 0;
    var live: u64 = 0;
    var spent: u64 = 0;
    for (p.entries, inputs, 0..) |e, x, i| {
        if (i < 4 * 512) try t.expectEqual(48, e.mean()) else if (i < 6 * 512) try t.expectEqual(42, e.mean());
        bytes += @as(u64, e.hidden) * 1536 * (e.n1 + e.n2) / 128 + 4 * (1536 + e.hidden);
        live += x.alive;
        spent += x.alive * e.mean();
    }
    try t.expectEqual(bytes, p.bytes);
    try t.expect(bytes <= cfg.cap and spent <= live * 384 / 10);
    try expectError(error.OverBudget, allocateConfig(t.allocator, cfg, inputs[0..512], 512, .{}));
}

test "M5 PAIR1 Flash scrub floor uses live counts before padding and survives a tight cap" {
    const t = std.testing;
    var cfg = (Options{ .target_tenths = 24 }).config(true);
    const inputs = [_]Expert{
        .{ .alive = 0, .fisher = 0 },    .{ .alive = 7168, .fisher = 0 },
        .{ .alive = 5376, .fisher = 0 }, .{ .alive = 5377, .fisher = 0 },
    } ++ @as([6]Expert, @splat(.{ .alive = 7168, .fisher = 1 }));
    cfg.floor_max_frac = 0.5;
    cfg.cap = 4 * (10 * 1536 + 128 + 7 * 7168 + 5376 + 5504) +
        24 * ((128 + 7168) * 48 + 5376 * 32 + 5504 * 36 + 3 * 7168 * (32 + 36));
    const p = try allocateConfig(t.allocator, cfg, &inputs, 2, .{});
    defer p.deinit(t.allocator);
    try t.expectEqual(48, p.entries[0].mean());
    try t.expectEqual(48, p.entries[1].mean());
    try t.expectEqual(32, p.entries[2].mean());
    try t.expectEqual(cfg.cap, p.bytes);
    cfg.cap -= 24 * 128 * 4 + 1;
    try expectError(error.OverBudget, allocateConfig(t.allocator, cfg, &inputs, 2, .{}));
}

test "M5 PAIR1 Nano uses full grid for clean asymmetric splits and supports custom rates" {
    const t = std.testing;
    const inputs: [4]Expert = @splat(.{ .alive = 4050, .fisher = 1 });
    const cfg = (Options{ .target_tenths = 30, .scrub_floor = .on }).config(false);
    const p = try allocateConfig(t.allocator, cfg, &inputs, inputs.len, .{});
    defer p.deinit(t.allocator);
    for (p.entries) |e| {
        try t.expectEqual(48, e.mean());
        try t.expectEqual(@as(u8, 52), e.n1);
        try t.expectEqual(@as(u8, 44), e.n2);
    }

    var opts = Options{ .target_tenths = 27.5, .w1_bonus_n = 8, .floor_max_frac = 0.30 };
    try opts.setRates(&.{ 36, 40, 48, 56 });
    const c275 = opts.config(false);
    try t.expectEqualSlices(u8, &.{ 36, 40, 48, 56 }, c275.rateList());
    try t.expectEqual(Entry{ .hidden = 4096, .n1 = 60, .n2 = 52 }, Entry.split(4096, 56, 8));
    var mix: [10]Expert = @splat(.{ .alive = 4096, .fisher = 1 });
    mix[0].fisher = 0.01;
    mix[9].fisher = 100;
    const p275 = try allocateConfig(t.allocator, c275, &mix, mix.len, .{});
    defer p275.deinit(t.allocator);
    for (p275.entries) |e| {
        try t.expect(std.mem.indexOfScalar(u8, c275.rateList(), e.mean()) != null);
        try t.expectEqual(@as(u8, 8), e.n1 - e.n2);
    }

    // setRates does not corrupt existing palette on error.
    try expectError(error.BadRatePalette, opts.setRates(&.{ 40, 36 }));
    try t.expectEqualSlices(u8, &.{ 36, 40, 48, 56 }, opts.config(false).rateList());

    // floor_max_frac = 0.0, 1.0, 2-rate scrub_floor, 1.5 bpw (24), and target bounds validation.
    var c_zero = opts.config(false);
    c_zero.floor_max_frac = 0.0;
    const p_zero = try allocateConfig(t.allocator, c_zero, &mix, mix.len, .{});
    defer p_zero.deinit(t.allocator);
    for (p_zero.entries) |e| try t.expect(e.mean() >= 40);

    var opts_two = Options{ .target_tenths = 20, .scrub_floor = .on, .floor_max_frac = 1.0 };
    try opts_two.setRates(&.{ 24, 48 });
    const c_two = opts_two.config(false);
    const scrub_in = [_]Expert{
        .{ .alive = 1000, .fisher = 1 }, .{ .alive = 1000, .fisher = 1 }, // <=50% dead -> max rate (48)
        .{ .alive = 2800, .fisher = 1 }, .{ .alive = 2800, .fisher = 1 }, // <=75% live -> 2nd highest (24)
    };
    const p_two = try allocateConfig(t.allocator, c_two, &scrub_in, 2, .{});
    defer p_two.deinit(t.allocator);
    try t.expectEqual(@as(u8, 48), p_two.entries[0].mean());
    try t.expectEqual(@as(u8, 24), p_two.entries[2].mean());
    try t.expectEqual(@as(u8, 24), p_two.entries[2].n1);
    try t.expectEqual(@as(u8, 24), p_two.entries[2].n2);

    var c_hi = c275;
    c_hi.target_tenths = 37.5;
    try expectError(error.InvalidRateTarget, allocateConfig(t.allocator, c_hi, &mix, mix.len, .{}));
    var c_lo = c_zero;
    c_lo.target_tenths = 24;
    try expectError(error.InvalidRateTarget, allocateConfig(t.allocator, c_lo, &mix, mix.len, .{}));
}

test "M5 PAIR1 widest fallback breaks equal-padded ties by descending live channels" {
    const t = std.testing;
    const cfg = (Options{ .target_tenths = 24 }).config(true);
    const inputs = [_]Expert{
        .{ .alive = 2525, .fisher = 1 }, .{ .alive = 2525, .fisher = 1 },
        .{ .alive = 2525, .fisher = 1 }, .{ .alive = 2525, .fisher = 1 },
        .{ .alive = 7041, .fisher = 1 }, .{ .alive = 7168, .fisher = 1 },
        .{ .alive = 7168, .fisher = 1 }, .{ .alive = 7168, .fisher = 1 },
    };
    const p = try allocateConfig(t.allocator, cfg, &inputs, 4, .{});
    defer p.deinit(t.allocator);
    for (p.entries[0..4]) |e| try t.expectEqual(48, e.mean());
    var floored_full: usize = 0;
    for (p.entries[4..8], inputs[4..8]) |e, x| {
        if (e.mean() == 32 and x.alive == 7168) floored_full += 1;
    }
    try t.expectEqual(1, floored_full);
}

test "M5 PAIR1 validate rejects floor-rate target under strict floor_max_frac and floorLimit avoids decimal truncation" {
    const t = std.testing;
    // V4-27: target equal to r[0] (28 => 1.75 bpw => target_tenths = 17.5) is infeasible when floor_max_frac < 1.0.
    var cfg_floor = Recipe.nano20.config();
    cfg_floor.target_tenths = 17.5;
    cfg_floor.floor_max_frac = 0.30;
    try expectError(error.InvalidRateTarget, cfg_floor.validate());
    cfg_floor.floor_max_frac = 1.0;
    try cfg_floor.validate();

    // V4-31: 100 * 0.29 = 28.999999999999996 in IEEE-754 f64; floorLimit must admit 29 experts, not 28.
    var cfg_29 = Config{
        .latent = 768,
        .hidden = 4096,
        .rates = &.{ 32, 48 },
        .target_tenths = 27.1,
        .w1_bonus_n = 0,
        .cap = 100_000_000_000,
        .floor_max_frac = 0.29,
    };
    try t.expectEqual(@as(usize, 29), cfg_29.floorLimit(100));
    const census: [100]Expert = @splat(.{ .alive = 128, .fisher = 1 });
    const plan = try allocateConfig(t.allocator, cfg_29, &census, 100, .{});
    defer plan.deinit(t.allocator);
    var floors: usize = 0;
    for (plan.entries) |e| floors += @intFromBool(e.mean() == 32);
    try t.expectEqual(@as(usize, 29), floors);
}
