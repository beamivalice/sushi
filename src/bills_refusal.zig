//! Memory formatting (`Mem`), user-wire warnings, load memory refusal texts, preflight availability lines,
//! and budget-below texts (MLX-free, host tier).
const std = @import("std");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const log = @import("log.zig");
const bills_machine = @import("bills_machine.zig");
const testing = std.testing;

/// Ceiling for `--memory-budget-gb` and `memory_budget_gb` in tenths of GiB (512.0 GiB).
pub const memory_budget_max_tenths: u32 = 5120;

/// Format tenths of GiB compactly (`46` for 460, `45.5` for 455).
pub fn formatTenthsGb(buf: []u8, tenths: u32) []const u8 {
    if (tenths % 10 == 0) return std.fmt.bufPrint(buf, "{d}", .{tenths / 10}) catch "?";
    return std.fmt.bufPrint(buf, "{d}.{d}", .{ tenths / 10, tenths % 10 }) catch "?";
}

/// Format tenths of GiB always with 1 decimal digit (`46.0` for 460, `45.5` for 455).
pub fn formatTenthsGbDecimal(buf: []u8, tenths: u32) []const u8 {
    return std.fmt.bufPrint(buf, "{d}.{d}", .{ tenths / 10, tenths % 10 }) catch "?";
}

/// `limits` are `vm.global_user_wire_limit` and `vm.user_wire_limit` (0 = unreadable); the lower binds.
/// Past it prefill slows down with no error. The suggestion matches a declared `iogpu.wired_limit_mb` that holds the
/// load; otherwise it is the need rounded up to 100 MB, never above `total_ram` less a floor.
pub fn userWireWarning(buf: []u8, owned_bytes: u64, limits: [2]u64, wired_limit: u64, total_ram: u64) ?[]const u8 {
    const names = [2][]const u8{ "vm.global_user_wire_limit", "vm.user_wire_limit" };
    const bind: usize = if (limits[0] == 0 or (limits[1] != 0 and limits[1] < limits[0])) 1 else 0;
    const limit = limits[bind];
    if (limit == 0) return null;
    const need = owned_bytes +| bills_machine.USER_WIRE_MARGIN_BYTES;
    if (need <= limit) return null;
    const u = Mem.unitOf(need, limit);
    const head = "[mem] warning: this load wires {f} but {s} is {f}: prefill will run slower. ";
    const args = .{ Mem.need(need, u), names[bind], Mem.have(limit, u) };
    // A declared GPU limit that holds the load is the user's choice: the user-wire limits come up to match it. The wired
    // bytes span every loaded model, so no one model's smaller pack is offered.
    const mb = if (wired_limit >= need) wired_limit >> 20 else bills_machine.wiredLimitMbThatFits(need, 0, total_ram) orelse
        return std.fmt.bufPrint(buf, head ++ "This Mac cannot wire that much: use a lower --memory-budget-gb", args) catch null;
    var cmd: [192]u8 = undefined;
    return std.fmt.bufPrint(buf, head ++ "Raise it: {s} (resets at reboot)", args ++ .{bills_machine.wireLimitsCommand(&cmd, mb)}) catch null;
}

var user_wire_warned = std.atomic.Value(bool).init(false);

/// Warns once per process, after the weights and expert slabs are mapped, when they pass the user-wire cap.
pub fn warnUserWireLimit() void {
    if (user_wire_warned.cmpxchgStrong(false, true, .monotonic, .monotonic) != null) return;
    var buf: [384]u8 = undefined;
    const limits = [2]u64{ bills_machine.readSysctlU64("vm.global_user_wire_limit"), bills_machine.readSysctlU64("vm.user_wire_limit") };
    const c = bills_machine.ceilingNow();
    if (userWireWarning(&buf, model_weights.ownedBytesTotal(), limits, c.declared orelse 0, c.total_ram)) |line|
        log.warn("{s}\n", .{line});
}

/// The unit of every memory figure in one refusal text and its log line: GB (2^30 bytes) with one decimal, or whole MB
/// (2^20) when the text's largest figure is under 1 GB.
pub const MemUnit = enum {
    mb,
    gb,

    pub fn of(largest: u64) MemUnit {
        return if (largest < 1 << 30) .mb else .gb;
    }

    fn count(unit: MemUnit, bytes: u64, up: bool) u64 {
        return switch (unit) {
            .mb => if (up) std.math.divCeil(u64, bytes, 1 << 20) catch unreachable else bytes >> 20,
            .gb => (bytes *| 10 +| (if (up) @as(u64, (1 << 30) - 1) else 0)) >> 30,
        };
    }
};

/// A memory figure as a refusal prints it (`{f}`): a need rounded up, what is available rounded down, and a shortfall
/// that is their printed difference, so a refusal never shows its need equal to what is available, nor arithmetic
/// that does not add up.
pub const Mem = struct {
    units: u64,
    unit: MemUnit,

    /// The unit of a text whose largest figures are `a` and `b`.
    pub fn unitOf(a: u64, b: u64) MemUnit {
        return MemUnit.of(@max(a, b));
    }

    pub fn need(bytes: u64, unit: MemUnit) Mem {
        return .{ .units = unit.count(bytes, true), .unit = unit };
    }

    pub fn have(bytes: u64, unit: MemUnit) Mem {
        return .{ .units = unit.count(bytes, false), .unit = unit };
    }

    pub fn short(need_bytes: u64, have_bytes: u64, unit: MemUnit) Mem {
        return .{ .units = unit.count(need_bytes, true) -| unit.count(have_bytes, false), .unit = unit };
    }

    pub fn format(self: Mem, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self.unit) {
            .mb => try w.print("{d} MB", .{self.units}),
            .gb => try w.print("{d}.{d} GB", .{ self.units / 10, self.units % 10 }),
        }
    }
};

pub fn sushiAvailableLine(buf: []u8, a: bills_machine.SushiAvailable, wired_limit_mb: u64) []const u8 {
    const bytes = a.bytes orelse return "no memory figure could be read: the check admits the load";
    const u = Mem.unitOf(bytes, @max(a.free orelse 0, a.gpuAllows() orelse 0));
    const free: FreeRam = .{ .free = a.free, .unit = u };
    return (switch (a.bound()) {
        .free_ram => if (a.gpuAllows()) |gpu|
            std.fmt.bufPrint(buf, "bound by free RAM, {f}; the GPU memory limit allows {f}", .{ Mem.have(bytes, u), Mem.have(gpu, u) })
        else
            std.fmt.bufPrint(buf, "bound by free RAM, {f}", .{Mem.have(bytes, u)}),
        .wired_limit => std.fmt.bufPrint(buf, "bound by the GPU memory limit (iogpu.wired_limit_mb = {d} MB): {f} beside what is already loaded; {f}", .{ wired_limit_mb, Mem.have(bytes, u), free }),
        .gpu_limit => std.fmt.bufPrint(buf, "bound by the GPU memory limit (macOS's default): {f} beside what is already loaded; {f}", .{ Mem.have(bytes, u), free }),
    }) catch "bound by free RAM or the GPU memory limit";
}

const FreeRam = struct {
    free: ?u64,
    unit: MemUnit,
    pub fn format(self: FreeRam, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.free) |f| return w.print("{f} of RAM free", .{Mem.have(f, self.unit)});
        return w.writeAll("free RAM unread");
    }
};

pub const LoadMemoryRefusal = struct {
    needed: u64,
    avail: bills_machine.SushiAvailable,
    /// `iogpu.wired_limit_mb` as set (0: macOS's default).
    wired_limit_mb: u64 = 0,
    /// What a raised `iogpu.wired_limit_mb` holds beside the load: the buffers already active (none for the budget
    /// check) and the unplanned margin. No default: a limit named without it is refused by the check it names.
    wired_beside: u64,
    total_ram: u64 = 0,
    knob: Knob = .none,
    check: Check = .preflight,
    /// A resident load of a pack that can stream its experts: the largest `--memory-budget-gb` (in tenths of GiB) that fits (0: none does).
    stream_fits_tenths: u32 = 0,
    /// Legacy whole-GiB streaming suggestion for direct test callers; superseded by `stream_fits_tenths` when nonzero.
    stream_fits_gb: u64 = 0,
    /// Whether a published pack of this model is smaller (`packs.smallerPack`); unknown for a pack it does not list.
    smaller_pack: SmallerPack = .unknown,

    pub const SmallerPack = enum { unknown, none, exists };

    /// The check that refused: the preflight (which `--skip-mem-preflight` skips), the streamed load's fit under its
    /// ceiling, or the ssd budget with its planned KV against the GPU limit as a whole (no RAM term, nothing beside).
    pub const Check = enum { preflight, fit, budget };

    /// `from_flag`: the launch flag set the value, so it outranks the model's setting and only a restart changes it.
    pub const Knob = union(enum) {
        none,
        /// The requested context and the largest that fits (0: none does).
        ctx_size: struct { requested: u64, fits: u32, from_flag: bool = false },
        /// The total memory budget in tenths of GiB and the largest the planner fits (0: none does).
        memory_budget: struct { tenths: u32, fits_tenths: u32, from_flag: bool = false },
        /// The legacy weights-only ssd budget in GiB and the largest the planner fits (0: none does).
        ssd_budget: struct { gb: u64, fits_gb: u64, from_flag: bool = false },
    };

    /// The `iogpu.wired_limit_mb` that holds the load, or null when this Mac cannot wire that much.
    pub fn wiredLimitThatFits(self: LoadMemoryRefusal) ?u64 {
        return bills_machine.wiredLimitMbThatFits(self.needed, self.wired_beside, self.total_ram);
    }
};

/// The text a refused load shows in the log, the HTTP answer and the web UI: a headline, the numbers, then the actions
/// that fit the bound, most effective first, and the override last.
pub fn loadMemoryRefusalText(buf: []u8, r: LoadMemoryRefusal) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    writeLoadMemoryRefusal(&w, r) catch return "Not enough memory to load this model. The server log has the figures.";
    return std.mem.trimEnd(u8, w.buffered(), "\n");
}

fn writeLoadMemoryRefusal(w: *std.Io.Writer, r: LoadMemoryRefusal) std.Io.Writer.Error!void {
    const a = r.avail;
    const ram_short = if (a.free) |f| r.needed -| f else 0;
    const gpu_room = a.gpuAllows();
    const gpu_short = if (gpu_room) |g| r.needed -| g else 0;
    const u = Mem.unitOf(r.needed, @max(a.bytes orelse 0, @max(a.free orelse 0, gpu_room orelse 0)));
    // Past what this Mac can ever give the GPU, freeing RAM cannot load it.
    const ram_helps = gpu_short == 0 or r.wiredLimitThatFits() != null;
    const need = Mem.need(r.needed, u);
    try w.print("Not enough memory to load this model.\n", .{});
    switch (a.bound()) {
        .free_ram => {
            try w.print("It needs {f}, and only {f} of RAM is free right now (other apps and the system hold the rest)", .{ need, Mem.have(a.bytes.?, u) });
            if (gpu_room) |gpu| {
                if (gpu_short > 0)
                    try w.print("; your GPU memory limit allows only {f}, about {f} short as well", .{ Mem.have(gpu, u), Mem.short(r.needed, gpu, u) })
                else
                    try w.print("; your GPU memory limit would allow {f}", .{Mem.have(gpu, u)});
            }
            if (ram_helps) try w.print(". Free about {f} more.\n", .{Mem.short(r.needed, a.bytes.?, u)}) else try w.print(".\n", .{});
        },
        .wired_limit, .gpu_limit => {
            try w.print("It needs {f}", .{need});
            if (r.check == .budget) try w.print(" for SSD streaming and the context it plans", .{});
            try w.print(", and the GPU memory limit (", .{});
            if (r.wired_limit_mb > 0) try w.print("iogpu.wired_limit_mb = {d} MB", .{r.wired_limit_mb}) else try w.print("macOS's default", .{});
            if (r.total_ram > 0 and r.wired_limit_mb << 20 > r.total_ram) try w.print(", capped at the {f} of RAM", .{Mem.have(r.total_ram, u)});
            if (r.check != .budget)
                try w.print(") leaves {f} beside what is already loaded", .{Mem.have(a.bytes.?, u)})
            else if (r.wired_limit_mb > 0)
                try w.print(") leaves {f} once {f} stays unplanned under it", .{ Mem.have(a.bytes.?, u), Mem.need(r.wired_beside, u) })
            else
                try w.print(") is {f}", .{Mem.have(a.bytes.?, u)});
            try w.print(": about {f} short.", .{Mem.short(r.needed, a.bytes.?, u)});
            if (a.free) |f| {
                try w.print(" {f} of RAM is free", .{Mem.have(f, u)});
                if (ram_short > 0) try w.print(", about {f} short as well", .{Mem.short(r.needed, f, u)});
                try w.print(".", .{});
            } else if (r.check == .preflight) try w.print(" The free RAM could not be read.", .{});
            try w.print("\n", .{});
        },
    }
    try w.print("To load it:\n", .{});
    if (r.stream_fits_tenths > 0) {
        var fits_buf: [16]u8 = undefined;
        try w.print("- Stream its experts from the SSD: set Memory budget (GiB) in this model's settings (--memory-budget-gb) to {s} or less: much less memory, slower decode.\n", .{formatTenthsGb(&fits_buf, r.stream_fits_tenths)});
    } else if (r.stream_fits_gb > 0) {
        try w.print("- Stream its experts from the SSD: set Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to {d} or less: much less memory, slower decode.\n", .{r.stream_fits_gb});
    }
    const free_short = if (a.free) |f| Mem.short(r.needed, f, u) else Mem.short(0, 0, u);
    // What this text lists after the GPU action, which may point to it.
    const knob_fits = switch (r.knob) {
        .none => false,
        .ctx_size => |c| c.fits > 0,
        .memory_budget => |b| b.fits_tenths > 0,
        .ssd_budget => |b| b.fits_gb > 0,
    };
    const later = knob_fits or r.smaller_pack == .exists or r.check == .preflight;
    if (a.bound() == .free_ram) {
        if (ram_helps) try writeRamAction(w, free_short);
        if (gpu_short > 0) try writeGpuAction(w, r, later);
    } else {
        try writeGpuAction(w, r, later or (ram_short > 0 and ram_helps));
        if (ram_short > 0 and ram_helps) try writeRamAction(w, free_short);
    }
    switch (r.knob) {
        .none => {},
        .ctx_size => |c| if (c.fits > 0) {
            if (c.from_flag)
                try w.print("- Restart sushi with --ctx-size {d} or less (it is {d}; the flag outranks Context length in Settings).\n", .{ c.fits, c.requested })
            else
                try w.print("- Lower Context length in this model's settings (--ctx-size) to {d} or less (it is {d}).\n", .{ c.fits, c.requested });
        },
        .memory_budget => |b| if (b.fits_tenths > 0) {
            var fits_buf: [16]u8 = undefined;
            var asked_buf: [16]u8 = undefined;
            const fits_s = formatTenthsGb(&fits_buf, b.fits_tenths);
            const asked_s = formatTenthsGb(&asked_buf, b.tenths);
            if (b.from_flag)
                try w.print("- Restart sushi with --memory-budget-gb {s} (it is {s}; the flag outranks Memory budget (GiB) in Settings): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s })
            else
                try w.print("- Lower Memory budget (GiB) in this model's settings (--memory-budget-gb) to {s} (it is {s}): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s });
        },
        .ssd_budget => |b| if (b.fits_gb > 0) {
            if (b.from_flag)
                try w.print("- Restart sushi with --ssd-budget-gb {d} (it is {d}; the flag outranks Memory for SSD streaming (GiB) in Settings): a smaller expert cache, slower decode.\n", .{ b.fits_gb, b.gb })
            else
                try w.print("- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to {d} (it is {d}): a smaller expert cache, slower decode.\n", .{ b.fits_gb, b.gb });
        },
    }
    // A pack the build does not list may have no smaller one: offered only where the build lists one.
    if (r.smaller_pack == .exists) try w.print("- Use a smaller pack of this model.\n", .{});
    if (r.check != .preflight) return;
    try w.print("- Last resort: --skip-mem-preflight (or \"Skip the memory check before loading\" in Settings) skips this check; the load can then fail later or stall the Mac.", .{});
}

fn writeRamAction(w: *std.Io.Writer, short: Mem) std.Io.Writer.Error!void {
    try w.print("- Quit other apps or unload another model to free about {f}, then retry: the check reads free memory when the load starts, so a retry sees what you freed.\n", .{short});
}

/// `later`: the text lists another option after this one.
fn writeGpuAction(w: *std.Io.Writer, r: LoadMemoryRefusal, later: bool) std.Io.Writer.Error!void {
    const mb = r.wiredLimitThatFits() orelse
        return w.print("- This Mac cannot give the GPU enough memory for it, even with a raised limit{s}.\n", .{if (later) ": use one of the options below" else ""});
    var cmd: [192]u8 = undefined;
    try w.print("- Raise the GPU memory limit in Terminal: {s} (it resets at reboot), then restart sushi: the limit is read when sushi starts.\n", .{bills_machine.wireLimitsCommand(&cmd, mb)});
}

/// The `[preflight]` line's figures: the weights, a streamed load's expert cache, and the warmup and context beside them,
/// adding up to `needed`.
pub fn preflightLine(buf: []u8, config: *const model_mod.ModelConfig, weights: u64, needed: u64, avail_line: []const u8) []const u8 {
    const u = MemUnit.of(needed);
    const cache: u64 = if (config.expert_streaming) config.expert_cache_bytes else 0;
    const total = Mem.need(needed, u);
    const w = Mem.need(weights, u);
    const c = Mem.need(cache, u);
    // The last term is the printed difference, so the line adds up.
    const rest: Mem = .{ .units = total.units -| w.units -| c.units, .unit = u };
    return (if (cache > 0)
        std.fmt.bufPrint(buf, "weights {f}, expert cache {f}, warmup and context {f}: needs {f} ({s})", .{ w, c, rest, total, avail_line })
    else
        std.fmt.bufPrint(buf, "weights {f}, warmup and context {f}: needs {f} ({s})", .{ w, rest, total, avail_line })) catch avail_line;
}

/// The resident-model budget's refusal (`--max-resident-mem`, no loaded model can be evicted): `needed` for this load,
/// `cap` the budget and `held` what the loaded models in use hold.
pub fn residentBudgetRefusalText(buf: []u8, needed: u64, cap: u64, held: u64, models: usize) []const u8 {
    const u = Mem.unitOf(needed, cap);
    return std.fmt.bufPrint(buf, "Not enough memory to load this model: it needs {f}, and the resident-model budget (--max-resident-mem, {f}) has {f} left beside the {d} loaded model(s), each in use.\n" ++
        "To load it:\n- Unload a model on the Models page (or with Unload in Sushibar), then retry.\n" ++
        "- Restart sushi with a larger --max-resident-mem <size>, or 0 for none (a launch flag; Settings has none).", .{ Mem.need(needed, u), Mem.have(cap, u), Mem.have(cap -| held, u), models }) catch
        "Not enough memory to load this model: it would pass the resident-model budget (--max-resident-mem).";
}

/// The smallest ssd budget that plans: its GiB and what its plan holds beside the expert cache.
pub const BudgetFloor = struct { gb: u64, held: u64 };

/// Concrete planner callback for `smallestBudgetGb` (returns bytes held beside the cache at `budget_bytes`, or null if refused).
pub const FloorPlanner = struct {
    ctx: ?*const anyopaque = null,
    held_at: *const fn (?*const anyopaque, u64) ?u64,

    pub fn heldAt(self: FloorPlanner, budget_bytes: u64) ?u64 {
        return self.held_at(self.ctx, budget_bytes);
    }

    pub fn from(comptime T: type, ptr: *const T) FloorPlanner {
        const Adapter = struct {
            fn call(ctx: ?*const anyopaque, budget_bytes: u64) ?u64 {
                const self: *const T = @ptrCast(@alignCast(ctx.?));
                return self.heldAt(budget_bytes);
            }
        };
        return .{ .ctx = @ptrCast(ptr), .held_at = Adapter.call };
    }

    pub fn fromStateless(comptime f: fn (u64) ?u64) FloorPlanner {
        const Adapter = struct {
            fn call(_: ?*const anyopaque, budget_bytes: u64) ?u64 {
                return f(budget_bytes);
            }
        };
        return .{ .ctx = null, .held_at = Adapter.call };
    }
};

/// The smallest `--ssd-budget-gb` above `asked_gb`, up to the 512 `parseSsdBudgetGb` takes, whose plan the planner makes
/// (`heldAt(bytes)` is what it holds beside its cache, null when it refuses that budget); null when none up to 512 does.
pub fn smallestBudgetGb(asked_gb: u64, planner: FloorPlanner) ?BudgetFloor {
    const top: u64 = 512;
    if (asked_gb >= top or planner.heldAt(top << 30) == null) return null;
    var lo = asked_gb;
    var hi = top;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (planner.heldAt(mid << 30) == null) lo = mid else hi = mid;
    }
    return .{ .gb = hi, .held = planner.heldAt(hi << 30).? };
}

/// Who set a streamed load's ssd budget: `--ssd-budget-gb` (which outranks the model's setting), the setting, or
/// the RAM default the GPU memory limit leaves room for.
pub const BudgetSource = enum { flag, setting, ram_default };

/// The refusal of an ssd budget below what a streamed pack holds beside two cache slots per layer.
/// `smaller`: a published pack of the model is smaller (`packs.smallerPack`).
pub fn ssdBudgetBelowText(buf: []u8, asked_gb: u64, floor: ?BudgetFloor, source: BudgetSource, smaller: bool) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    writeSsdBudgetBelow(&w, asked_gb, floor, source, smaller) catch return "This model's SSD streaming memory is too small to load it.";
    return w.buffered();
}

fn writeSsdBudgetBelow(w: *std.Io.Writer, asked_gb: u64, floor: ?BudgetFloor, source: BudgetSource, smaller: bool) std.Io.Writer.Error!void {
    try w.print("This model's SSD streaming memory is too small to load it.\n", .{});
    switch (source) {
        .flag => try w.print("--ssd-budget-gb (which outranks Memory for SSD streaming (GiB) in Settings) is {d}", .{asked_gb}),
        .setting => try w.print("Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is {d}", .{asked_gb}),
        .ram_default => try w.print("Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is unset; the GPU memory limit leaves room for a default of {d}", .{asked_gb}),
    }
    const f = floor orelse return w.print(", and no setting up to 512 holds this pack beside its expert cache{s}.", .{if (smaller) ": use a smaller pack" else ""});
    try w.print(", and this pack holds {f} beside its expert cache, which needs room for two experts per layer. ", .{Mem.need(f.held, MemUnit.of(f.held))});
    switch (source) {
        .flag => try w.print("Restart sushi with --ssd-budget-gb {d} or more.", .{f.gb}),
        .setting => try w.print("Set it to {d} or more.", .{f.gb}),
        .ram_default => try w.print("Free GPU memory (quit other apps or unload another model) and set it to {d} or more{s}.", .{ f.gb, if (smaller) ", or use a smaller pack" else "" }),
    }
}

/// Minimum total RAM budget floor and breakdown for `--memory-budget-gb` refusals.
pub const MemoryBudgetFloor = struct {
    min_tenths: u32,
    total_need_bytes: u64,
    weights_and_scratch_bytes: u64,
    cache_floor_bytes: u64,
    serving_bytes: u64,
};

/// Refusal text for a `--memory-budget-gb` / `memory_budget_gb` budget below the minimum total RAM requirement
/// (resident weights + streaming scratch + 2-slot cache floor + serving/KV/arena).
pub fn memoryBudgetBelowText(buf: []u8, asked_tenths: u32, floor: ?MemoryBudgetFloor, source: BudgetSource, smaller: bool) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    writeMemoryBudgetBelow(&w, asked_tenths, floor, source, smaller) catch return "This model's memory budget is too small to load it.";
    return w.buffered();
}

fn writeMemoryBudgetBelow(w: *std.Io.Writer, asked_tenths: u32, floor: ?MemoryBudgetFloor, source: BudgetSource, smaller: bool) std.Io.Writer.Error!void {
    var asked_buf: [16]u8 = undefined;
    const asked_s = formatTenthsGb(&asked_buf, asked_tenths);
    try w.print("This model's memory budget is too small to load it.\n", .{});
    switch (source) {
        .flag => try w.print("--memory-budget-gb (which outranks Memory budget (GiB) in Settings) is {s}", .{asked_s}),
        .setting => try w.print("Memory budget (GiB) in this model's settings (--memory-budget-gb) is {s}", .{asked_s}),
        .ram_default => try w.print("Memory budget (GiB) in this model's settings (--memory-budget-gb) is unset; available memory leaves {s}", .{asked_s}),
    }
    const f = floor orelse return w.print(", and no setting up to 512.0 holds this pack beside its expert cache and serving{s}.", .{if (smaller) ": use a smaller pack" else ""});
    if (f.min_tenths > memory_budget_max_tenths) {
        return w.print(", and no setting up to 512.0 holds this pack beside its expert cache and serving{s}.", .{if (smaller) ": use a smaller pack" else ""});
    }
    const u = MemUnit.of(f.total_need_bytes);
    var min_buf: [16]u8 = undefined;
    const min_s = formatTenthsGbDecimal(&min_buf, f.min_tenths);
    try w.print(", and the minimum load needs {f} (weights and scratch {f}, expert cache floor {f}, serving/KV/arena {f}). ", .{
        Mem.need(f.total_need_bytes, u),
        Mem.need(f.weights_and_scratch_bytes, u),
        Mem.need(f.cache_floor_bytes, u),
        Mem.need(f.serving_bytes, u),
    });
    switch (source) {
        .flag => try w.print("Restart sushi with --memory-budget-gb {s} or more.", .{min_s}),
        .setting => try w.print("Set Memory budget (GiB) (--memory-budget-gb) to {s} or more.", .{min_s}),
        .ram_default => try w.print("Free GPU memory (quit other apps or unload another model) and set --memory-budget-gb {s} or more{s}.", .{ min_s, if (smaller) ", or use a smaller pack" else "" }),
    }
}

test "the user-wire warning fires when the wired bytes pass the lower macOS limit" {
    const t = std.testing;
    const GiB: u64 = 1 << 30;
    // M5 Max 128 GB: `vm.global_user_wire_limit` defaults to memsize less 20.62 GB.
    const ram: u64 = 137_438_953_472;
    const default_limit: u64 = 116_820_000_000;
    // A streamed DeepSeek load's owned bytes are its ssd budget less the 1 GiB MLX pool.
    const owned = struct {
        fn at(budget_gib: u64) u64 {
            return (budget_gib - 1) * (1 << 30);
        }
    }.at;
    var buf: [384]u8 = undefined;
    try t.expect(userWireWarning(&buf, owned(108), .{ default_limit, default_limit }, 125_000 << 20, ram) == null);
    for ([_]u64{ 111, 114 }) |b| {
        const line = userWireWarning(&buf, owned(b), .{ default_limit, default_limit }, 125_000 << 20, ram) orelse return error.TestExpectedWarning;
        try t.expect(std.mem.indexOf(u8, line, "vm.global_user_wire_limit is 108.7 GB") != null);
        // The declared GPU limit covers the load: the user-wire limits match it.
        try t.expect(std.mem.indexOf(u8, line, "sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000") != null);
    }
    const line = userWireWarning(&buf, owned(111), .{ default_limit, default_limit }, 0, ram).?;
    try t.expect(std.mem.indexOf(u8, line, "wires 111.0 GB") != null);
    try t.expect(std.mem.indexOf(u8, line, "iogpu.wired_limit_mb=113700 vm.global_user_wire_limit=119223091200 ") != null);
    try t.expect(userWireWarning(&buf, owned(114), .{ 125_000_000_000, 125_000_000_000 }, 125_000 << 20, ram) == null);
    // The per-process limit binds when it is the lower one; unreadable limits never warn.
    try t.expect(std.mem.indexOf(u8, userWireWarning(&buf, owned(111), .{ 125_000_000_000, default_limit }, 0, ram).?, "vm.user_wire_limit is") != null);
    try t.expect(userWireWarning(&buf, owned(114), .{ 0, 0 }, 0, ram) == null);
    // A 96 GB Mac: the default limit is 15% under memsize; the suggestion stays 12 GB under RAM.
    const ram96: u64 = 103_079_215_104;
    const limit96: u64 = 87_600_000_000;
    try t.expect(userWireWarning(&buf, 80 * GiB, .{ limit96, limit96 }, 0, ram96) == null);
    const l96 = userWireWarning(&buf, 83 * GiB, .{ limit96, limit96 }, 0, ram96).?;
    try t.expect(std.mem.indexOf(u8, l96, "iogpu.wired_limit_mb=86100 vm.global_user_wire_limit=90282393600 ") != null);
    // Past what the Mac may wire, raising the limit cannot help: the line says so.
    const none = userWireWarning(&buf, 95 * GiB, .{ limit96, limit96 }, 0, ram96).?;
    try t.expect(std.mem.indexOf(u8, none, "sudo") == null);
    try t.expect(std.mem.indexOf(u8, none, "--memory-budget-gb") != null);
}

test "bill pin: the wire-limit sentences" {
    const gib: u64 = 1 << 30;
    var buf: [384]u8 = undefined;
    var cmd: [192]u8 = undefined;
    try std.testing.expectEqualStrings("sudo sysctl iogpu.wired_limit_mb=120000 vm.global_user_wire_limit=125829120000 vm.user_wire_limit=125829120000", bills_machine.wireLimitsCommand(&cmd, 120_000));
    const cannot = userWireWarning(&buf, 117 * gib, .{ 116 * gib, 116 * gib }, 0, 128 * gib).?;
    try std.testing.expectEqualStrings("[mem] warning: this load wires 118.0 GB but vm.global_user_wire_limit is 116.0 GB: prefill will run slower. This Mac cannot wire that much: use a lower --memory-budget-gb", cannot);
    const raise = userWireWarning(&buf, 100 * gib, .{ 96 * gib, 96 * gib }, 0, 128 * gib).?;
    try std.testing.expectEqualStrings("[mem] warning: this load wires 101.0 GB but vm.global_user_wire_limit is 96.0 GB: prefill will run slower. Raise it: sudo sysctl iogpu.wired_limit_mb=103500 vm.global_user_wire_limit=108527616000 vm.user_wire_limit=108527616000 (resets at reboot)", raise);
    try std.testing.expect(userWireWarning(&buf, 10 * gib, .{ 116 * gib, 116 * gib }, 0, 128 * gib) == null);
}

test "a refused load's message names the bound in words, the shortfall and the bound's first action" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const has = struct {
        fn f(text: []const u8, part: []const u8) !void {
            errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
            try testing.expect(std.mem.indexOf(u8, text, part) != null);
        }
    }.f;
    // Free RAM binds: 12 GB free under a 28 GB floor, a 20 GB load.
    const by_free = bills_machine.sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib);
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.free_ram, by_free.bound());
    const free_text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_free, .wired_limit_mb = 29696, .wired_beside = 1 * gib, .total_ram = 32 * gib, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536 } } });
    try has(free_text, "Not enough memory to load this model.\n");
    try has(free_text, "only 12.0 GB of RAM is free right now (other apps and the system hold the rest); your GPU memory limit would allow 28.0 GB");
    try has(free_text, "Free about 8.0 GB more.");
    try has(free_text, "To load it:\n- Quit other apps or unload another model to free about 8.0 GB, then retry");
    try has(free_text, "- Lower Context length in this model's settings (--ctx-size) to 65536 or less (it is 262144).");
    try testing.expect(std.mem.endsWith(u8, free_text, "the load can then fail later or stall the Mac."));
    // The declared limit binds: its floor less 10 GB loaded leaves 18 GB; the raise holds the load, the loaded and the margin.
    const by_floor = bills_machine.sushiAvailable(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib);
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.wired_limit, by_floor.bound());
    const floor_text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 64 * gib, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15 } } });
    try has(floor_text, "the GPU memory limit (iogpu.wired_limit_mb = 29696 MB) leaves 18.0 GB beside what is already loaded: about 2.0 GB short.");
    // The command the Settings page builds (`#wiredCmd`): the GPU limit and both user wire limits, from one rule.
    try has(floor_text, "To load it:\n- Raise the GPU memory limit in Terminal: sudo sysctl iogpu.wired_limit_mb=31800 vm.global_user_wire_limit=33344716800 vm.user_wire_limit=33344716800 (it resets at reboot), then restart sushi: the limit is read when sushi starts.");
    try has(floor_text, "- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 15 (it is 18)");
    // A limit this Mac cannot wire is not offered.
    const no_raise = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 32 * gib });
    try has(no_raise, "This Mac cannot give the GPU enough memory for it");
    try testing.expect(std.mem.indexOf(u8, no_raise, "sudo sysctl") == null);
    // The shortfall rounds up to a tenth of a GB.
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib + 1, .avail = by_free, .wired_beside = 0 }), "Free about 8.1 GB more.");
    // The preflight line names the bound in words.
    try testing.expectEqualStrings("bound by free RAM, 12.0 GB; the GPU memory limit allows 28.0 GB", sushiAvailableLine(&buf, by_free, 29696));
    try testing.expectEqualStrings("bound by the GPU memory limit (iogpu.wired_limit_mb = 29696 MB): 18.0 GB beside what is already loaded; 40.0 GB of RAM free", sushiAvailableLine(&buf, by_floor, 29696));
}

test "a load refused by free RAM with the GPU limit short too names both actions, and doing both loads it" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // 64 GB Mac at macOS's default limit (a 48 GB working set), an 11 GB model loaded, 12 GB of RAM free; a 40 GB load.
    const before = bills_machine.sushiAvailable(12 * gib, 0, 48 * gib, 11 * gib, null);
    const r = LoadMemoryRefusal{ .needed = 40 * gib, .avail = before, .wired_beside = 12 * gib, .total_ram = 64 * gib };
    const text = loadMemoryRefusalText(&buf, r);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expectEqual(bills_machine.SushiAvailable.Bound.free_ram, before.bound());
    try testing.expect(std.mem.indexOf(u8, text, "your GPU memory limit allows only 37.0 GB, about 3.0 GB short as well. Free about 28.0 GB more.") != null);
    try testing.expect(std.mem.indexOf(u8, text, "- Quit other apps or unload another model to free about 28.0 GB") != null);
    const mb = r.wiredLimitThatFits().?;
    var cmd: [192]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, text, bills_machine.wireLimitsCommand(&cmd, mb)) != null);
    // Freeing what it names and raising the limit to what it names admits the load.
    const after = bills_machine.sushiAvailable(12 * gib + 28 * gib, 0, mb << 20, 11 * gib, null);
    try testing.expect(!bills_machine.memInsufficientForLoad(30 * gib, after.bytes, 40 * gib));
}

test "a GPU-limit refusal says to restart sushi after the sysctl, as Settings does: the limit is read once per process" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const by_floor = bills_machine.sushiAvailable(40 * gib, 0, 29 * gib, 10 * gib, 28 * gib);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = by_floor, .wired_limit_mb = 29696, .wired_beside = 11 * gib, .total_ram = 64 * gib });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "sudo sysctl") != null);
    try testing.expect(std.mem.indexOf(u8, text, "then restart sushi") != null);
    try testing.expect(std.mem.indexOf(u8, text, "then retry.") == null);
}

test "a refusal's memory figures: need up, available down, the shortfall their printed difference, one unit" {
    const gib: u64 = 1 << 30;
    const mib: u64 = 1 << 20;
    var buf: [128]u8 = undefined;
    const u = MemUnit.of(2 * gib + gib / 4);
    try testing.expectEqual(MemUnit.gb, u);
    // 2.25 GiB needed, 0.08 GiB available: 2.3 GB, 0.0 GB, 2.3 GB short.
    try testing.expectEqualStrings("2.3 GB, 0.0 GB, 2.3 GB", try std.fmt.bufPrint(&buf, "{f}, {f}, {f}", .{ Mem.need(2 * gib + gib / 4, u), Mem.have(gib / 12, u), Mem.short(2 * gib + gib / 4, gib / 12, u) }));
    // One byte apart never prints equal.
    try testing.expectEqualStrings("5.1 GB > 5.0 GB", try std.fmt.bufPrint(&buf, "{f} > {f}", .{ Mem.need(5 * gib + 1, .gb), Mem.have(5 * gib + 1 - 1, .gb) }));
    try testing.expectEqualStrings("1.0 GB", try std.fmt.bufPrint(&buf, "{f}", .{Mem.need(gib, .gb)}));
    // Under 1 GB the text counts whole MB, so a 20 MB gap does not read as 0.3 GB against 0.2 GB.
    const small = MemUnit.of(297 * mib);
    try testing.expectEqual(MemUnit.mb, small);
    try testing.expectEqualStrings("298 MB, 276 MB, 22 MB", try std.fmt.bufPrint(&buf, "{f}, {f}, {f}", .{ Mem.need(297 * mib + 1, small), Mem.have(277 * mib - 1, small), Mem.short(297 * mib + 1, 277 * mib - 1, small) }));
    try testing.expectEqualStrings("0 MB", try std.fmt.bufPrint(&buf, "{f}", .{Mem.short(10 * mib, 20 * mib, small)}));
}

test "a load refused a byte short never shows its need equal to what is free, and its shortfall adds up" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const by_free = bills_machine.sushiAvailable(20 * gib, 0, 60 * gib, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 20 * gib + 1, .avail = by_free, .wired_beside = 0 });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "It needs 20.1 GB, and only 20.0 GB of RAM is free right now") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Free about 0.1 GB more.") != null);
}

test "an ssd budget below what a streamed pack holds is refused naming the smallest budget that plans, and what it holds" {
    const gib: u64 = 1 << 30;
    // The planner plans from 21 GiB; what it holds beside its cache is 19.5 GiB.
    const Planner = struct {
        fn heldAt(budget: u64) ?u64 {
            return if (budget >= 21 * gib) 19 * gib + gib / 2 else null;
        }
        fn never(_: u64) ?u64 {
            return null;
        }
    };
    const planner = FloorPlanner.fromStateless(Planner.heldAt);
    var buf: [1024]u8 = undefined;
    const text = ssdBudgetBelowText(&buf, 12, smallestBudgetGb(12, planner), .setting, false);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) is 12, and this pack holds 19.5 GB beside its expert cache") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Set it to 21 or more.") != null);
    // A RAM default the GPU memory limit left no room for names the setting unset, never a value the user chose.
    const unset = ssdBudgetBelowText(&buf, 0, smallestBudgetGb(0, planner), .ram_default, true);
    try testing.expect(std.mem.indexOf(u8, unset, "(--ssd-budget-gb) is unset; the GPU memory limit leaves room for a default of 0, and this pack holds 19.5 GB") != null);
    try testing.expect(std.mem.indexOf(u8, unset, "set it to 21 or more, or use a smaller pack.") != null);
    try testing.expectEqual(@as(?BudgetFloor, null), smallestBudgetGb(12, FloorPlanner.fromStateless(Planner.never)));
}

test "a load refusal names the setting it asks to lower by its Settings label and flag, and the flag alone when the flag set it" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = bills_machine.sushiAvailable(12 * gib, 0, 29 * gib, 0, 28 * gib);
    const has = struct {
        fn f(text: []const u8, part: []const u8) !void {
            errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ part, text });
            try testing.expect(std.mem.indexOf(u8, text, part) != null);
        }
    }.f;
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536 } } }), "- Lower Context length in this model's settings (--ctx-size) to 65536 or less (it is 262144).");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ctx_size = .{ .requested = 262144, .fits = 65536, .from_flag = true } } }), "- Restart sushi with --ctx-size 65536 or less (it is 262144; the flag outranks Context length in Settings).");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15 } } }), "- Lower Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 15 (it is 18)");
    try has(loadMemoryRefusalText(&buf, .{ .needed = 20 * gib, .avail = avail, .wired_beside = 0, .knob = .{ .ssd_budget = .{ .gb = 18, .fits_gb = 15, .from_flag = true } } }), "- Restart sushi with --ssd-budget-gb 15 (it is 18; the flag outranks Memory for SSD streaming (GiB) in Settings)");
}

test "a load this Mac can never give the GPU enough memory for offers no free-RAM action, which cannot help" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // M1's 32 GB gate: 47.2 GB needed, 20.1 GB of RAM free, the GPU limit allows 26.3 GB.
    const avail = bills_machine.sushiAvailable(20 * gib + gib / 10, 0, 26 * gib + gib * 3 / 10, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib + gib / 5, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
    try testing.expect(std.mem.indexOf(u8, text, "Quit other apps or unload another model to free about") == null);
    try testing.expect(std.mem.indexOf(u8, text, "Free about") == null);
}

test "a resident load of a pack that can stream names the ssd budget that fits" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = bills_machine.sushiAvailable(20 * gib, 0, 26 * gib, 0, null);
    const text = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .stream_fits_gb = 17 });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "- Stream its experts from the SSD: set Memory for SSD streaming (GiB) in this model's settings (--ssd-budget-gb) to 17 or less") != null);
}

test "the resident-model budget refusal gives its figures in one unit and its actions" {
    const gib: u64 = 1 << 30;
    var buf: [768]u8 = undefined;
    const text = residentBudgetRefusalText(&buf, 20 * gib + 1, 48 * gib, 40 * gib, 2);
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "it needs 20.1 GB, and the resident-model budget (--max-resident-mem, 48.0 GB) has 8.0 GB left beside the 2 loaded model(s), each in use.\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "\n- Unload a model on the Models page") != null);
}

test "a streamed load's preflight line names its expert cache as its own term" {
    const gib: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_streaming = true };
    cfg.expert_cache_bytes = 12 * gib + gib / 5;
    var buf: [256]u8 = undefined;
    const line = preflightLine(&buf, &cfg, 5 * gib, 20 * gib, "bound by free RAM, 30.0 GB");
    errdefer std.debug.print("{s}\n", .{line});
    try testing.expectEqualStrings("weights 5.0 GB, expert cache 12.2 GB, warmup and context 2.8 GB: needs 20.0 GB (bound by free RAM, 30.0 GB)", line);
    var resident = cfg;
    resident.expert_streaming = false;
    try testing.expectEqualStrings("weights 5.0 GB, warmup and context 15.0 GB: needs 20.0 GB (bound by free RAM, 30.0 GB)", preflightLine(&buf, &resident, 5 * gib, 20 * gib, "bound by free RAM, 30.0 GB"));
}

test "a refusal under a limit declared past the RAM names the cap, so the limit it states is what it leaves plus what stays unplanned" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // A 32 GB Mac at iogpu.wired_limit_mb 40000: the limit binds at the RAM, its floor 31 GiB under the 1 GiB margin.
    const text = loadMemoryRefusalText(&buf, .{ .needed = 40 * gib, .avail = .{ .bytes = 31 * gib, .free = null, .declared = 31 * gib }, .wired_limit_mb = 40000, .wired_beside = gib, .total_ram = 32 * gib, .check = .budget });
    errdefer std.debug.print("{s}\n", .{text});
    try testing.expect(std.mem.indexOf(u8, text, "(iogpu.wired_limit_mb = 40000 MB, capped at the 32.0 GB of RAM) leaves 31.0 GB once 1.0 GB stays unplanned under it") != null);
}

test "a load refusal that points to the options below lists one" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    // Past what this Mac can ever wire: each check, with and without a smaller pack and a budget that fits.
    for ([_]LoadMemoryRefusal.Check{ .preflight, .fit, .budget }) |check| for ([_]LoadMemoryRefusal.SmallerPack{ .none, .exists, .unknown }) |smaller| for ([_]u64{ 0, 7 }) |fits| {
        const avail: bills_machine.SushiAvailable = .{ .bytes = 20 * gib, .free = if (check == .budget) null else 24 * gib, .gpu = 20 * gib };
        const text = loadMemoryRefusalText(&buf, .{ .needed = 40 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .check = check, .smaller_pack = smaller, .knob = .{ .ssd_budget = .{ .gb = 30, .fits_gb = fits } } });
        errdefer std.debug.print("{s}\n", .{text});
        try testing.expect(std.mem.indexOf(u8, text, "This Mac cannot give the GPU enough memory for it") != null);
        const at = std.mem.indexOf(u8, text, "the options below") orelse continue;
        try testing.expect(std.mem.indexOf(u8, text[at..], "\n- ") != null);
    };
}

test "a load refusal offers a smaller pack only when the build lists one, and names none when that is unknown" {
    const gib: u64 = 1 << 30;
    var buf: [2048]u8 = undefined;
    const avail = bills_machine.sushiAvailable(20 * gib, 0, 26 * gib, 0, null);
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .smaller_pack = .none }), "smaller pack") == null);
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .smaller_pack = .exists }), "- Use a smaller pack of this model.\n") != null);
    // A pack the build does not list: the text never names an action the server has not checked.
    try testing.expect(std.mem.indexOf(u8, loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0 }), "smaller pack") == null);
    // Streaming, when it fits, is the first action.
    const streamed = loadMemoryRefusalText(&buf, .{ .needed = 47 * gib, .avail = avail, .wired_beside = 0, .total_ram = 32 * gib, .stream_fits_gb = 17 });
    try testing.expect(std.mem.indexOf(u8, streamed, "To load it:\n- Stream its experts from the SSD") != null);
}

test "memoryBudgetBelowText and LoadMemoryRefusal .memory_budget knob format exact tenths and breakdowns" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    var buf: [1024]u8 = undefined;
    const floor: MemoryBudgetFloor = .{
        .min_tenths = 423,
        .total_need_bytes = (@as(u64, 423) * gib) / 10,
        .weights_and_scratch_bytes = 35 * gib,
        .cache_floor_bytes = 2 * gib,
        .serving_bytes = 5 * gib,
    };
    const flag_msg = memoryBudgetBelowText(&buf, 385, floor, .flag, false);
    try t.expect(std.mem.indexOf(u8, flag_msg, "--memory-budget-gb 42.3 or more") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "is 38.5") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "weights and scratch") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "expert cache floor") != null);
    try t.expect(std.mem.indexOf(u8, flag_msg, "serving/KV/arena") != null);

    const setting_msg = memoryBudgetBelowText(&buf, 380, floor, .setting, false);
    try t.expect(std.mem.indexOf(u8, setting_msg, "Set Memory budget (GiB) (--memory-budget-gb) to 42.3 or more.") != null);

    const avail: bills_machine.SushiAvailable = .{ .bytes = 40 * gib, .free = 40 * gib, .gpu = 64 * gib };
    const refusal_flag = loadMemoryRefusalText(&buf, .{
        .needed = 46 * gib,
        .avail = avail,
        .wired_beside = 0,
        .knob = .{ .memory_budget = .{ .tenths = 460, .fits_tenths = 395, .from_flag = true } },
    });
    try t.expect(std.mem.indexOf(u8, refusal_flag, "Restart sushi with --memory-budget-gb 39.5 (it is 46;") != null);

    const refusal_stream = loadMemoryRefusalText(&buf, .{
        .needed = 64 * gib,
        .avail = avail,
        .wired_beside = 0,
        .stream_fits_tenths = 395,
    });
    try t.expect(std.mem.indexOf(u8, refusal_stream, "Memory budget (GiB) in this model's settings (--memory-budget-gb) to 39.5 or less") != null);
}
