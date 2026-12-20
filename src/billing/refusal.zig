//! Memory formatting (`Mem`), user-wire warnings, load memory refusal texts, preflight availability lines,
//! and budget-below texts (MLX-free, host tier).
const std = @import("std");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const bills_machine = @import("machine.zig");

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
        memory_budget: struct {
            tenths: u32,
            fits_tenths: u32,
            from_flag: bool = false,
            /// Active weight cap in tenths of GiB when paired under dual budget (0 = none).
            weight_cap_tenths: u32 = 0,
            weight_from_flag: bool = false,
            weight_from_legacy_ssd: bool = false,
        },
        /// The standalone weight budget in tenths of GiB and the largest the planner fits (0: none does).
        weight_budget: struct { tenths: u32, fits_tenths: u32, from_flag: bool = false },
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
        .weight_budget => |b| b.fits_tenths > 0,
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
            if (b.weight_cap_tenths > b.fits_tenths) {
                var wt_buf: [16]u8 = undefined;
                const wt_s = formatTenthsGb(&wt_buf, b.weight_cap_tenths);
                const wflag: []const u8 = if (b.weight_from_legacy_ssd) "--ssd-budget-gb" else "--weight-budget-gb";
                if (b.from_flag or b.weight_from_flag)
                    try w.print("- Restart sushi with --memory-budget-gb {s} (it is {s}) and lower {s} to {s} or less (it is {s}): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s, wflag, fits_s, wt_s })
                else
                    try w.print("- Lower Memory budget (GiB) in this model's settings (--memory-budget-gb) to {s} (it is {s}) and lower Weight budget (GiB) ({s}) to {s} or less (it is {s}): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s, wflag, fits_s, wt_s });
            } else if (b.from_flag)
                try w.print("- Restart sushi with --memory-budget-gb {s} (it is {s}; the flag outranks Memory budget (GiB) in Settings): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s })
            else
                try w.print("- Lower Memory budget (GiB) in this model's settings (--memory-budget-gb) to {s} (it is {s}): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s });
        },
        .weight_budget => |b| if (b.fits_tenths > 0) {
            var fits_buf: [16]u8 = undefined;
            var asked_buf: [16]u8 = undefined;
            const fits_s = formatTenthsGb(&fits_buf, b.fits_tenths);
            const asked_s = formatTenthsGb(&asked_buf, b.tenths);
            if (b.from_flag)
                try w.print("- Restart sushi with --weight-budget-gb {s} (it is {s}; the flag outranks Weight budget (GiB) in Settings): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s })
            else
                try w.print("- Lower Weight budget (GiB) in this model's settings (--weight-budget-gb) to {s} (it is {s}): a smaller expert cache, slower decode.\n", .{ fits_s, asked_s });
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

/// The startup `[kv-offload]` SSD bill line: live spill bytes for `conc × ctx` vs free SSD space on `dir`.
pub fn kvOffloadDiskLine(buf: []u8, bill: @import("../kv_offload/types.zig").SsdSpillBill, dir: []const u8, auto_capped_to: u32) []const u8 {
    if (bill.live_spill_bytes == 0) {
        const u = MemUnit.of(@max(bill.total_bytes, bill.slab_pool_bytes));
        return std.fmt.bufPrint(
            buf,
            "SSD bill: 0 B spill ({d}x{d} ctx needs {f}, fits inside {f} RAM slab pool; dir={s})",
            .{ bill.max_concurrent, bill.context_tokens, Mem.need(bill.total_bytes, u), Mem.have(bill.slab_pool_bytes, u), dir },
        ) catch buf[0..0];
    }
    const u = MemUnit.of(@max(bill.live_spill_bytes, bill.avail_bytes orelse 0));
    const per_u = MemUnit.of(bill.per_request_bytes);
    if (bill.avail_bytes) |avail| {
        if (auto_capped_to > 0) {
            return std.fmt.bufPrint(
                buf,
                "SSD bill: auto context capped to {d} tokens ({d}x{d} ctx needs {f}, {f} available after 4 GiB reserve at {s})",
                .{ auto_capped_to, bill.max_concurrent, auto_capped_to, Mem.need(bill.live_spill_bytes, u), Mem.have(avail, u), dir },
            ) catch buf[0..0];
        }
        return std.fmt.bufPrint(
            buf,
            "SSD bill: up to {f} for {d}x{d} ctx ({f}/req) at {s} ({f} available after 4 GiB reserve)",
            .{ Mem.need(bill.live_spill_bytes, u), bill.max_concurrent, bill.context_tokens, Mem.need(bill.per_request_bytes, per_u), dir, Mem.have(avail, u) },
        ) catch buf[0..0];
    }
    return std.fmt.bufPrint(
        buf,
        "SSD bill: up to {f} for {d}x{d} ctx ({f}/req) at {s} (free space unreadable)",
        .{ Mem.need(bill.live_spill_bytes, u), bill.max_concurrent, bill.context_tokens, Mem.need(bill.per_request_bytes, per_u), dir },
    ) catch buf[0..0];
}

/// Refusal message when `--kv-offload on` requires more SSD spill space than the offload volume has free.
pub fn kvOffloadDiskRefusalText(buf: []u8, bill: @import("../kv_offload/types.zig").SsdSpillBill, dir: []const u8) []const u8 {
    const avail = bill.avail_bytes orelse 0;
    const u = Mem.unitOf(bill.live_spill_bytes, avail);
    const per_u = MemUnit.of(bill.per_request_bytes);
    const short = Mem.need(bill.live_spill_bytes -| avail, u);
    return std.fmt.bufPrint(
        buf,
        "Not enough free SSD space for KV-cache offload: {d} slot(s) at {d} context tokens need up to {f} ({f}/req) in {s}, and {f} is available after the 4 GiB reserve (short {f}).\n" ++
            "To load it:\n" ++
            "- Lower --ctx-size (or ctx_size in model settings) to {d} tokens or fewer, or lower --max-concurrent.\n" ++
            "- Use a narrower --kv-quant (e.g. --kv-quant 4) to shrink offloaded KV pages.\n" ++
            "- Free at least {f} on {s}, or point --kv-offload-dir to a volume with more space.\n" ++
            "- Last resort: --skip-mem-preflight skips this preflight check (generations may fail with IoFailed if the disk fills).",
        .{
            bill.max_concurrent,
            bill.context_tokens,
            Mem.need(bill.live_spill_bytes, u),
            Mem.need(bill.per_request_bytes, per_u),
            dir,
            Mem.have(avail, u),
            short,
            bill.max_fitting_context,
            short,
            dir,
        },
    ) catch "Not enough free SSD space for KV-cache offload at the requested context size and concurrency.";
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

/// Refusal text for a `--weight-budget-gb` / `weight_budget_gb` (or legacy `--ssd-budget-gb`) cap below
/// the model's minimum streamed weights floor (resident weights + scratch + minimum expert cache slots).
pub fn weightBudgetBelowText(buf: []u8, asked_tenths: u32, min_weight_tenths: u32, source: BudgetSource) []const u8 {
    var asked_buf: [16]u8 = undefined;
    var min_buf: [16]u8 = undefined;
    const asked_s = formatTenthsGb(&asked_buf, asked_tenths);
    const min_s = formatTenthsGbDecimal(&min_buf, min_weight_tenths);
    return (switch (source) {
        .flag => std.fmt.bufPrint(buf, "--weight-budget-gb {s} is below this model's minimum streamed weights floor ({s} GiB for resident weights, scratch, and minimum expert cache slots). Restart sushi with --weight-budget-gb {s} or more.", .{ asked_s, min_s, min_s }),
        .setting => std.fmt.bufPrint(buf, "weight_budget_gb ({s} GiB) in this model's settings (--weight-budget-gb) is below this model's minimum streamed weights floor ({s} GiB for resident weights, scratch, and minimum expert cache slots). Set weight_budget_gb to {s} or more.", .{ asked_s, min_s, min_s }),
        .ram_default => std.fmt.bufPrint(buf, "weight budget {s} GiB is below this model's minimum streamed weights floor ({s} GiB for resident weights, scratch, and minimum expert cache slots). Set --weight-budget-gb {s} or more.", .{ asked_s, min_s, min_s }),
    }) catch "This model's weight budget is below its minimum streamed weights floor.";
}
