//! The device this process runs on, read once: the GPU's generation, class letter, compute units and core count,
//! physical RAM, and the OS version it runs under. Every kernel arm and machine-fact decision asks this profile;
//! nothing else reads the GPU's name, the OS version or the QA switch (`zig build lint`, rule `device-probe`).
const std = @import("std");
const builtin = @import("builtin");

/// A compute unit of a GPU that a kernel arm is written for. A later chip's own unit is a new tag here and a row in
/// `unit_rows`: no generation number implies a unit anywhere else.
pub const Unit = enum {
    /// The shader cores' SIMD groups: every Apple GPU has them, and every kernel has this arm.
    simd,
    /// The matrix units that arrived with generation 17 (M5), reached through MetalPerformancePrimitives' `matmul2d`.
    matrix_g17,
};

pub const Units = std.EnumSet(Unit);

/// The letter that ends an architecture name (`applegpu_g17s`). MLX's tile choices switch on it, so the stock ops held
/// to MLX's bytes do too: `p` is a phone, `d` the widest desktop class (dual-die Ultra), and an M5 Max reports `s`.
pub const Class = enum {
    g,
    s,
    c,
    d,
    p,
    other,

    fn of(letter: u8) Class {
        return switch (letter) {
            'g' => .g,
            's' => .s,
            'c' => .c,
            'd' => .d,
            'p' => .p,
            else => .other,
        };
    }
};

pub const Os = struct {
    major: u32 = 0,
    minor: u32 = 0,

    /// "26", "26.4", or "26.4.1". A part that is not a number reads as 0; when major is 0, minor is clamped to 0 so
    /// garbage like "x.5" never yields a partial version and never meets a floor.
    pub fn parse(text: []const u8) Os {
        var it = std.mem.splitScalar(u8, text, '.');
        const major = std.fmt.parseInt(u32, it.first(), 10) catch 0;
        if (major == 0) return .{};
        const minor: u32 = if (it.next()) |part| (std.fmt.parseInt(u32, part, 10) catch 0) else 0;
        return .{ .major = major, .minor = minor };
    }

    pub fn atLeast(self: Os, major: u32, minor: u32) bool {
        return self.major > major or (self.major == major and self.minor >= minor);
    }
};

const UnitRow = struct {
    unit: Unit,
    /// The first generation that has the unit, on a desktop class and on a phone.
    from: u32,
    from_phone: u32,
    /// The last generation whose unit this arm's kernels run on; null while every later one still does.
    until: ?u32 = null,
    /// The first OS whose Metal reaches the unit.
    os: Os,
};

/// The only place a chip generation is named. A generation past this table keeps the newest row's units, which is what
/// MLX's own dispatch assumes; a chip whose unit the `matrix_g17` kernels cannot use closes that row with `until` and
/// opens its own.
const unit_rows = [_]UnitRow{
    .{ .unit = .matrix_g17, .from = 17, .from_phone = 18, .os = .{ .major = 26, .minor = 2 } },
};

/// The newest generation a kernel here was run on. A load on a later one says so.
pub const newest_known: u32 = 17;

fn row(unit: Unit) ?UnitRow {
    for (unit_rows) |r| if (r.unit == unit) return r;
    return null;
}

/// Raw hardware and OS probe readings for pure `Profile.fromProbes` construction (no syscalls, IOKit, Metal, or env).
pub const Probes = struct {
    arch: []const u8 = "",
    os: []const u8 = "",
    withheld: bool = false,
    ram_bytes: u64 = 0,
    gpu_cores: u32 = 0,
};

pub const Profile = struct {
    /// 0 when the name names no Apple GPU generation.
    generation: u32,
    class: Class,
    /// What the chip has, under any OS and whatever the QA switch says.
    chip: Units,
    /// What a kernel may use: the chip's units that this OS reaches, down to `simd` alone when they are withheld.
    units: Units,
    os: Os,
    /// The QA switch: every unit past `simd` is withheld, so an M5 runs the arms an M1 to M4 runs.
    withheld: bool,
    /// Total physical RAM in bytes (`hw.memsize`), read once. 0 = unknown, never "tiny".
    ram_bytes: u64 = 0,
    /// Physical Apple Silicon GPU core count (`AGXAccelerator` `gpu-core-count`), read once without waking the GPU.
    /// 0 = unknown / unavailable.
    gpu_cores: u32 = 0,

    /// `arch` is Metal's architecture name, any case: `applegpu_g` or `g`, the generation's digits, at most one class
    /// letter. Anything else (a compiler target such as `air64_v27`) names no generation.
    pub fn from(arch: []const u8, os: Os, withheld: bool) Profile {
        return fromParts(arch, os, withheld, 0, 0);
    }

    /// Pure construction from raw probe inputs (`arch` string, `os` version string, QA switch, RAM bytes, GPU cores).
    pub fn fromProbes(probes: Probes) Profile {
        return fromParts(probes.arch, Os.parse(probes.os), probes.withheld, probes.ram_bytes, probes.gpu_cores);
    }

    fn fromParts(arch: []const u8, os: Os, withheld: bool, ram_bytes: u64, gpu_cores: u32) Profile {
        const parsed = parseArch(arch);
        var chip = Units.initOne(.simd);
        var units = Units.initOne(.simd);
        for (unit_rows) |r| {
            const first = if (parsed.class == .p) r.from_phone else r.from;
            if (parsed.generation < first) continue;
            if (r.until) |last| if (parsed.generation > last) continue;
            chip.insert(r.unit);
            if (!withheld and os.atLeast(r.os.major, r.os.minor)) units.insert(r.unit);
        }
        return .{
            .generation = parsed.generation,
            .class = parsed.class,
            .chip = chip,
            .units = units,
            .os = os,
            .withheld = withheld,
            .ram_bytes = ram_bytes,
            .gpu_cores = gpu_cores,
        };
    }

    pub fn has(self: Profile, unit: Unit) bool {
        return self.units.contains(unit);
    }

    /// Number of GPU dies: 2 for Ultra (`class == .d` on a recognized Apple GPU generation), 1 otherwise.
    pub fn dies(self: Profile) u8 {
        return if (self.generation > 0 and self.class == .d) 2 else 1;
    }

    /// True for dual-die Ultra silicon (`class == .d` on a recognized Apple GPU generation).
    pub fn isUltra(self: Profile) bool {
        return self.dies() == 2;
    }

    /// The chip has `unit` and only this OS keeps a kernel from it.
    pub fn osTooOldFor(self: Profile, unit: Unit) bool {
        const r = row(unit) orelse return false;
        return self.chip.contains(unit) and !self.os.atLeast(r.os.major, r.os.minor);
    }

    /// No kernel here has run on this generation: it is served as the newest one known.
    pub fn untested(self: Profile) bool {
        return self.generation > newest_known;
    }
};

/// A kernel's threadgroup sizes, the widest first. A GPU may grant a register-heavy kernel fewer threads than it asks;
/// the launch it refuses for size takes the next rung, and the kernel is written to give the same bytes at each.
pub const ThreadLadder = struct {
    rungs: []const u32,
    at: usize = 0,

    pub fn threads(self: ThreadLadder) u32 {
        return self.rungs[self.at];
    }

    pub fn hasNext(self: ThreadLadder) bool {
        return self.at + 1 < self.rungs.len;
    }

    /// The GPU refused the current rung: false when it was the last.
    pub fn stepDown(self: *ThreadLadder) bool {
        if (self.at + 1 >= self.rungs.len) return false;
        self.at += 1;
        return true;
    }
};

const Arch = struct { generation: u32 = 0, class: Class = .other };

fn parseArch(arch: []const u8) Arch {
    const none: Arch = .{};
    var buf: [64]u8 = undefined;
    if (arch.len == 0 or arch.len > buf.len) return none;
    const name = std.ascii.lowerString(&buf, arch);
    const tail = if (std.mem.startsWith(u8, name, "applegpu_g")) name[10..] else if (name[0] == 'g') name[1..] else return none;
    var digits: usize = 0;
    while (digits < tail.len and std.ascii.isDigit(tail[digits])) digits += 1;
    if (digits == 0 or tail.len - digits > 1) return none;
    if (digits < tail.len and !std.ascii.isAlphabetic(tail[digits])) return none;
    return .{
        .generation = std.fmt.parseInt(u32, tail[0..digits], 10) catch return none,
        .class = if (digits < tail.len) Class.of(tail[digits]) else .other,
    };
}

const State = enum(u8) { unread, reading, known };
const DeviceState = struct {
    state: std.atomic.Value(State) = .init(.unread),
    known: ?Profile = null,
    replaced: ?Profile = null,
};
/// True when this compile unit owns `device.state_cell` directly (`-Dunits=false`, monolithic
/// tests, standalone binaries, or `shared_cells*.o` under `-Dunits=true`). All other
/// `-Dunits=true` units (including test binaries linking `shared_cells_test.o`) resolve
/// `&storage` via `@extern("sushi_shared_device_state")`.
const is_state_owner: bool = blk: {
    const root = @import("root");
    if (@hasDecl(root, "sushi_test_units")) break :blk @hasDecl(root, "sushi_test_local_shared_cells");
    const units_enabled: bool = if (@hasDecl(root, "unit_split"))
        root.unit_split.units_enabled
    else if (builtin.is_test)
        false
    else
        @hasDecl(root, "sushi_unit");
    if (!units_enabled) break :blk true;
    if (!@hasDecl(root, "sushi_unit")) break :blk false;
    const u = root.sushi_unit;
    if (@TypeOf(u) == bool) break :blk false;
    break :blk u == .shared_cells;
};
pub const state_cell = struct {
    pub const is_shared_cell: bool = true;
    pub const cell_name: []const u8 = "device_state";
    var storage: DeviceState = .{};
    var cached: std.atomic.Value(?*DeviceState) = .init(null);

    fn addr() callconv(.c) *anyopaque {
        return @ptrCast(&storage);
    }

    comptime {
        if (is_state_owner) {
            @export(&addr, .{ .name = "sushi_shared_device_state", .visibility = .hidden });
        }
    }

    pub inline fn get() *DeviceState {
        if (is_state_owner) return &storage;
        if (cached.load(.monotonic)) |p| return p;
        const getter = @extern(*const fn () callconv(.c) *anyopaque, .{ .name = "sushi_shared_device_state" });
        const p: *DeviceState = @ptrCast(@alignCast(getter()));
        cached.store(p, .monotonic);
        return p;
    }

    pub inline fn keep() void {
        if (is_state_owner) {
            std.mem.doNotOptimizeAway(&addr);
            std.mem.doNotOptimizeAway(&storage);
        }
    }
};

/// The profile of this process's device. The first call reads the hardware; any thread may make it.
pub fn current() Profile {
    const st = state_cell.get();
    if (st.replaced) |p| return p;
    while (true) switch (st.state.load(.acquire)) {
        .known => return st.known.?,
        .reading => std.atomic.spinLoopHint(),
        .unread => if (st.state.cmpxchgStrong(.unread, .reading, .acquire, .acquire) == null) {
            st.known = read();
            st.state.store(.known, .release);
        },
    };
}

/// A test's device: `current` answers `p` until the returned scope ends. Tests only, one thread.
pub fn withProfile(p: Profile) Scope {
    const st = state_cell.get();
    const before = st.replaced;
    st.replaced = p;
    return .{ .before = before };
}

pub const Scope = struct {
    before: ?Profile,

    pub fn end(self: Scope) void {
        state_cell.get().replaced = self.before;
    }
};

/// A test's matrix units: `null` leaves the GPU as it is, `true` grants them (a routing or bill test only: on a box without
/// them no kernel arm may be built), `false` withholds them. The matrix units alone move, so a scope nests inside another.
pub fn forceMatrix(on: ?bool) Scope {
    const st = state_cell.get();
    const before = st.replaced;
    if (on) |yes| {
        var p = current();
        if (yes) {
            p.chip.insert(.matrix_g17);
            p.units.insert(.matrix_g17);
            p.withheld = false;
        } else {
            p.units.remove(.matrix_g17);
            p.withheld = true;
        }
        st.replaced = p;
    }
    return .{ .before = before };
}

/// This process's device with every unit past `simd` withheld, as the QA switch gives it.
pub fn simdOnly() Profile {
    var p = current();
    p.units = Units.initOne(.simd);
    p.withheld = true;
    return p;
}

fn read() Profile {
    var arch_buf: [64]u8 = undefined;
    var os_buf: [64]u8 = undefined;
    return Profile.fromProbes(.{
        .arch = archName(&arch_buf),
        .os = osVersion(&os_buf),
        .withheld = envIsOne("SUSHI_FORCE_GPU_FAMILY_FALLBACK"),
        .ram_bytes = readRamBytes(),
        .gpu_cores = readGpuCores(),
    });
}

fn envIsOne(name: [*:0]const u8) bool {
    const value = std.mem.span(std.c.getenv(name) orelse return false);
    return value.len > 0 and value[0] == '1';
}

const id = ?*anyopaque;
extern "c" fn MTLCreateSystemDefaultDevice() id;
extern "c" fn object_getClass(obj: id) id;
extern "c" fn class_getInstanceMethod(cls: id, sel: ?*anyopaque) ?*anyopaque;
extern "c" fn method_getTypeEncoding(m: ?*anyopaque) ?[*:0]const u8;
extern "c" fn objc_msgSend() void;
extern "c" fn sel_registerName(name: [*:0]const u8) ?*anyopaque;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*const anyopaque, newlen: usize) c_int;
extern "c" fn IOServiceMatching(name: [*:0]const u8) ?*anyopaque;
extern "c" fn IOServiceGetMatchingServices(port: u32, matching: ?*anyopaque, iter: *u32) i32;
extern "c" fn IOIteratorNext(iter: u32) u32;
extern "c" fn IORegistryEntryCreateCFProperty(entry: u32, key: ?*const anyopaque, alloc: ?*anyopaque, opts: u32) ?*anyopaque;
extern "c" fn IOObjectRelease(obj: u32) i32;
extern "c" fn CFGetTypeID(cf: ?*const anyopaque) usize;
extern "c" fn CFNumberGetTypeID() usize;
extern "c" fn CFStringCreateWithCString(alloc: ?*anyopaque, s: [*:0]const u8, enc: u32) ?*const anyopaque;
extern "c" fn CFNumberGetValue(num: ?*const anyopaque, typ: u32, out: *anyopaque) u8;
extern "c" fn CFRelease(cf: ?*const anyopaque) void;

fn canonicalEncodingMatches(raw: [*:0]const u8, expected: []const u8) bool {
    var out_i: usize = 0;
    var i: usize = 0;
    while (raw[i] != 0) : (i += 1) {
        const c = raw[i];
        switch (c) {
            '0'...'9', 'r', 'n', 'N', 'o', 'O', 'R', 'V' => continue,
            else => {
                if (out_i >= expected.len or expected[out_i] != c) return false;
                out_i += 1;
            },
        }
    }
    return out_i == expected.len;
}

fn hasObjcMethod(target: id, name: [*:0]const u8, expected: []const u8) bool {
    const obj = target orelse return false;
    const cls = object_getClass(obj) orelse return false;
    const sel = sel_registerName(name) orelse return false;
    const method = class_getInstanceMethod(cls, sel) orelse return false;
    const enc = method_getTypeEncoding(method) orelse return false;
    return canonicalEncodingMatches(enc, expected);
}

fn send(comptime R: type, target: id, name: [*:0]const u8) R {
    const f: *const fn (id, ?*anyopaque) callconv(.c) R = @ptrCast(&objc_msgSend);
    return f(target, sel_registerName(name));
}

/// Process GPU-architecture override: canonical `SUSHI_METAL_GPU_ARCH` wins when set (even if empty,
/// clearing any inherited legacy var), else legacy `MLX_METAL_GPU_ARCH`. Returns `null` when unset or empty.
pub fn gpuArchEnv() ?[]const u8 {
    if (std.c.getenv("SUSHI_METAL_GPU_ARCH")) |forced| {
        const text = std.mem.span(forced);
        return if (text.len > 0) text else null;
    }
    if (std.c.getenv("MLX_METAL_GPU_ARCH")) |forced| {
        const text = std.mem.span(forced);
        return if (text.len > 0) text else null;
    }
    return null;
}

/// The GPU architecture name the engine dispatches on: `SUSHI_METAL_GPU_ARCH` (legacy `MLX_METAL_GPU_ARCH`)
/// when set, else the system GPU's. Empty without a GPU. For a log line or a store's identity; a decision asks `current`.
pub fn archName(buf: []u8) []const u8 {
    if (gpuArchEnv()) |text| return copyInto(buf, text);
    return systemArchName(buf);
}

/// The units of the system GPU itself, whatever `SUSHI_METAL_GPU_ARCH` / `MLX_METAL_GPU_ARCH` names:
/// the GPU class a byte pin was proven on is the hardware's, which a rehearsal as another GPU does not change.
pub fn systemChip() Units {
    var buf: [64]u8 = undefined;
    return Profile.from(systemArchName(&buf), .{ .major = 0, .minor = 0 }, false).chip;
}

/// The system GPU's own name; empty without a GPU.
fn systemArchName(buf: []u8) []const u8 {
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    const gpu = MTLCreateSystemDefaultDevice() orelse return "";
    if (!hasObjcMethod(gpu, "release", "v@:")) return "";
    defer send(void, gpu, "release");
    if (!hasObjcMethod(gpu, "architecture", "@@:")) return "";
    const arch = send(id, gpu, "architecture") orelse return "";
    if (!hasObjcMethod(arch, "name", "@@:")) return "";
    const name = send(id, arch, "name") orelse return "";
    if (!hasObjcMethod(name, "UTF8String", "*@:")) return "";
    const text = send(?[*:0]const u8, name, "UTF8String") orelse return "";
    return copyInto(buf, std.mem.span(text));
}

/// The OS product version, whole ("26.4.1"); empty when it cannot be read.
pub fn osVersion(buf: []u8) []const u8 {
    var len: usize = buf.len;
    if (sysctlbyname("kern.osproductversion", buf.ptr, &len, null, 0) != 0) return "";
    return std.mem.sliceTo(buf[0..@min(len, buf.len)], 0);
}

/// Total physical RAM in bytes (`hw.memsize`). 0 on failure.
fn readRamBytes() u64 {
    var total_mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (sysctlbyname("hw.memsize", @ptrCast(&total_mem), &len, null, 0) != 0) return 0;
    if (len != @sizeOf(u64)) return 0;
    return total_mem;
}

/// Physical Apple Silicon GPU core count from IORegistry (`AGXAccelerator` `gpu-core-count`),
/// without waking the GPU. 0 on failure or non-macOS.
fn readGpuCores() u32 {
    if (comptime builtin.os.tag != .macos) return 0;
    const matching = IOServiceMatching("AGXAccelerator") orelse return 0;
    var iter: u32 = 0;
    if (IOServiceGetMatchingServices(0, matching, &iter) != 0) return 0;
    defer _ = IOObjectRelease(iter);
    const entry = IOIteratorNext(iter);
    if (entry == 0) return 0;
    defer _ = IOObjectRelease(entry);
    const utf8: u32 = 0x08000100;
    const k_cores = CFStringCreateWithCString(null, "gpu-core-count", utf8) orelse return 0;
    defer CFRelease(k_cores);
    const prop = IORegistryEntryCreateCFProperty(entry, k_cores, null, 0) orelse return 0;
    defer CFRelease(prop);
    if (CFGetTypeID(prop) != CFNumberGetTypeID()) return 0;
    var cores_i64: i64 = 0;
    if (CFNumberGetValue(prop, 4, @ptrCast(&cores_i64)) == 0) return 0;
    if (cores_i64 <= 0 or cores_i64 > 4096) return 0;
    return @intCast(cores_i64);
}

fn copyInto(buf: []u8, text: []const u8) []const u8 {
    const n = @min(text.len, buf.len);
    @memcpy(buf[0..n], text[0..n]);
    return buf[0..n];
}

const testing = std.testing;
const ok_os: Os = .{ .major = 26, .minor = 6 };

fn matrix(arch: []const u8, os: Os, held: bool) bool {
    return Profile.from(arch, os, held).has(.matrix_g17);
}

test "device: the system chip is the hardware's whatever SUSHI_METAL_GPU_ARCH or MLX_METAL_GPU_ARCH names" {
    const saved_canon = std.c.getenv("SUSHI_METAL_GPU_ARCH");
    var keep_canon: [64]u8 = undefined;
    const kept_canon: ?[:0]u8 = if (saved_canon) |v| std.fmt.bufPrintSentinel(&keep_canon, "{s}", .{std.mem.span(v)}, 0) catch unreachable else null;
    defer if (kept_canon) |v| {
        _ = setenv("SUSHI_METAL_GPU_ARCH", v.ptr, 1);
    } else {
        _ = unsetenv("SUSHI_METAL_GPU_ARCH");
    };
    const saved_legacy = std.c.getenv("MLX_METAL_GPU_ARCH");
    var keep_legacy: [64]u8 = undefined;
    const kept_legacy: ?[:0]u8 = if (saved_legacy) |v| std.fmt.bufPrintSentinel(&keep_legacy, "{s}", .{std.mem.span(v)}, 0) catch unreachable else null;
    defer if (kept_legacy) |v| {
        _ = setenv("MLX_METAL_GPU_ARCH", v.ptr, 1);
    } else {
        _ = unsetenv("MLX_METAL_GPU_ARCH");
    };
    _ = unsetenv("SUSHI_METAL_GPU_ARCH");
    _ = unsetenv("MLX_METAL_GPU_ARCH");
    const real = systemChip();
    for ([_][*:0]const u8{ "applegpu_g13s", "applegpu_g17s" }) |name| {
        _ = setenv("MLX_METAL_GPU_ARCH", name, 1);
        try std.testing.expect(real.eql(systemChip()));
        _ = unsetenv("MLX_METAL_GPU_ARCH");
        _ = setenv("SUSHI_METAL_GPU_ARCH", name, 1);
        try std.testing.expect(real.eql(systemChip()));
        _ = unsetenv("SUSHI_METAL_GPU_ARCH");
    }
}

test "device: gpuArchEnv reads SUSHI_METAL_GPU_ARCH with MLX_METAL_GPU_ARCH fallback and canonical precedence" {
    const saved_canon = std.c.getenv("SUSHI_METAL_GPU_ARCH");
    var keep_canon: [64]u8 = undefined;
    const kept_canon: ?[:0]u8 = if (saved_canon) |v| std.fmt.bufPrintSentinel(&keep_canon, "{s}", .{std.mem.span(v)}, 0) catch unreachable else null;
    defer if (kept_canon) |v| {
        _ = setenv("SUSHI_METAL_GPU_ARCH", v.ptr, 1);
    } else {
        _ = unsetenv("SUSHI_METAL_GPU_ARCH");
    };
    const saved_legacy = std.c.getenv("MLX_METAL_GPU_ARCH");
    var keep_legacy: [64]u8 = undefined;
    const kept_legacy: ?[:0]u8 = if (saved_legacy) |v| std.fmt.bufPrintSentinel(&keep_legacy, "{s}", .{std.mem.span(v)}, 0) catch unreachable else null;
    defer if (kept_legacy) |v| {
        _ = setenv("MLX_METAL_GPU_ARCH", v.ptr, 1);
    } else {
        _ = unsetenv("MLX_METAL_GPU_ARCH");
    };

    _ = unsetenv("SUSHI_METAL_GPU_ARCH");
    _ = unsetenv("MLX_METAL_GPU_ARCH");
    try testing.expectEqual(@as(?[]const u8, null), gpuArchEnv());

    // Legacy-only fallback.
    _ = setenv("MLX_METAL_GPU_ARCH", "applegpu_g13s", 1);
    try testing.expectEqualStrings("applegpu_g13s", gpuArchEnv().?);

    // Canonical beats legacy.
    _ = setenv("SUSHI_METAL_GPU_ARCH", "applegpu_g17s", 1);
    try testing.expectEqualStrings("applegpu_g17s", gpuArchEnv().?);

    // Canonical empty suppresses legacy fallback.
    _ = setenv("SUSHI_METAL_GPU_ARCH", "", 1);
    try testing.expectEqual(@as(?[]const u8, null), gpuArchEnv());

    // Canonical-only.
    _ = unsetenv("MLX_METAL_GPU_ARCH");
    _ = setenv("SUSHI_METAL_GPU_ARCH", "applegpu_g15s", 1);
    try testing.expectEqualStrings("applegpu_g15s", gpuArchEnv().?);
}

test "device: a name that is no Apple GPU generation has the SIMD arm alone" {
    for ([_][]const u8{ "", "garbage", "air64_v27", "AIR64_V27", "metal_27", "foo17", "gfoobar27", "g17dd", "applegpu_g", "applegpu_g17_extra" }) |arch| {
        const p = Profile.from(arch, ok_os, false);
        try testing.expectEqual(@as(u32, 0), p.generation);
        try testing.expect(p.units.eql(Units.initOne(.simd)));
        try testing.expect(p.chip.eql(Units.initOne(.simd)));
    }
}

test "device: the matrix units start at generation 17, at 18 on a phone, whatever the name's case or prefix" {
    for ([_][]const u8{ "applegpu_g17s", "AppleGPU_G17S", "applegpu_g17", "g17", "applegpu_g17d", "applegpu_g18s", "g18", "applegpu_g18p", "g18p", "applegpu_g20c" }) |arch| {
        try testing.expect(matrix(arch, ok_os, false));
    }
    for ([_][]const u8{ "applegpu_g13c", "applegpu_g14g", "applegpu_g15s", "applegpu_g16s", "applegpu_g16", "g16", "applegpu_g17p", "g17p" }) |arch| {
        try testing.expect(!matrix(arch, ok_os, false));
        try testing.expect(Profile.from(arch, ok_os, false).has(.simd));
    }
}

test "device: the generation and the class letter are read off the name" {
    const p = Profile.from("applegpu_g17s", ok_os, false);
    try testing.expectEqual(@as(u32, 17), p.generation);
    try testing.expectEqual(Class.s, p.class);
    try testing.expectEqual(Class.d, Profile.from("AppleGPU_G13D", ok_os, false).class);
    try testing.expectEqual(Class.p, Profile.from("g18p", ok_os, false).class);
    try testing.expectEqual(Class.other, Profile.from("applegpu_g17", ok_os, false).class);
    try testing.expectEqual(Class.other, Profile.from("applegpu_g17x", ok_os, false).class);
    try testing.expectEqual(@as(u32, 17), Profile.from("applegpu_g17x", ok_os, false).generation);
}

test "device: dies and isUltra distinguish Ultra from Max, Pro, base, phone, VM, and generation-less names" {
    const cases = [_]struct { arch: []const u8, dies: u8, ultra: bool }{
        .{ .arch = "applegpu_g17d", .dies = 2, .ultra = true },
        .{ .arch = "applegpu_g13d", .dies = 2, .ultra = true },
        .{ .arch = "AppleGPU_G15D", .dies = 2, .ultra = true },
        .{ .arch = "g17d", .dies = 2, .ultra = true },
        .{ .arch = "G17D", .dies = 2, .ultra = true },
        .{ .arch = "applegpu_g17s", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g16s", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g17c", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g15c", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g17g", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g17p", .dies = 1, .ultra = false },
        .{ .arch = "g18p", .dies = 1, .ultra = false },
        .{ .arch = "", .dies = 1, .ultra = false },
        .{ .arch = "air64_v27", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g17", .dies = 1, .ultra = false },
        .{ .arch = "metal_d", .dies = 1, .ultra = false },
        .{ .arch = "d", .dies = 1, .ultra = false },
        .{ .arch = "g0d", .dies = 1, .ultra = false },
        .{ .arch = "applegpu_g0d", .dies = 1, .ultra = false },
    };
    for (cases) |c| {
        const p = Profile.fromProbes(.{ .arch = c.arch, .os = "26.4" });
        try testing.expectEqual(c.dies, p.dies());
        try testing.expectEqual(c.ultra, p.isUltra());
    }
}

test "device: fromProbes builds pure profiles with RAM, GPU cores, OS, and QA switch" {
    const empty = Profile.fromProbes(.{});
    try testing.expectEqual(@as(u32, 0), empty.generation);
    try testing.expectEqual(Class.other, empty.class);
    try testing.expectEqual(@as(u32, 0), empty.os.major);
    try testing.expectEqual(@as(u32, 0), empty.os.minor);
    try testing.expectEqual(@as(u64, 0), empty.ram_bytes);
    try testing.expectEqual(@as(u32, 0), empty.gpu_cores);
    try testing.expectEqual(@as(u8, 1), empty.dies());
    try testing.expect(!empty.isUltra());
    try testing.expect(empty.units.eql(Units.initOne(.simd)));

    const gib: u64 = 1 << 30;
    const ultra = Profile.fromProbes(.{
        .arch = "AppleGPU_G17D",
        .os = "26.2.1",
        .withheld = false,
        .ram_bytes = 256 * gib,
        .gpu_cores = 64,
    });
    try testing.expectEqual(@as(u32, 17), ultra.generation);
    try testing.expectEqual(Class.d, ultra.class);
    try testing.expectEqual(@as(u32, 26), ultra.os.major);
    try testing.expectEqual(@as(u32, 2), ultra.os.minor);
    try testing.expectEqual(@as(u64, 256 * gib), ultra.ram_bytes);
    try testing.expectEqual(@as(u32, 64), ultra.gpu_cores);
    try testing.expectEqual(@as(u8, 2), ultra.dies());
    try testing.expect(ultra.isUltra());
    try testing.expect(ultra.has(.matrix_g17));

    const held = Profile.fromProbes(.{
        .arch = "applegpu_g17d",
        .os = "26.4",
        .withheld = true,
        .ram_bytes = 512 * gib,
        .gpu_cores = 80,
    });
    try testing.expect(held.withheld);
    try testing.expect(!held.has(.matrix_g17));
    try testing.expect(held.chip.contains(.matrix_g17));
    try testing.expectEqual(@as(u64, 512 * gib), held.ram_bytes);
    try testing.expectEqual(@as(u32, 80), held.gpu_cores);
    try testing.expect(held.isUltra());
}

test "device: an OS older than a unit's floor keeps the chip's unit from its kernels, and the profile says which leg is missing" {
    try testing.expect(matrix("applegpu_g17d", Os.parse("26.2"), false));
    try testing.expect(matrix("applegpu_g17d", Os.parse("27.0"), false));
    const old = Profile.from("applegpu_g17s", Os.parse("26.1"), false);
    try testing.expect(!old.has(.matrix_g17));
    try testing.expect(old.chip.contains(.matrix_g17));
    try testing.expect(old.osTooOldFor(.matrix_g17));
    const m4 = Profile.from("applegpu_g16s", Os.parse("26.1"), false);
    try testing.expect(!m4.chip.contains(.matrix_g17));
    try testing.expect(!m4.osTooOldFor(.matrix_g17));
}

test "device: the QA switch withholds every unit past SIMD and leaves the chip's own list alone" {
    const p = Profile.from("applegpu_g17d", Os.parse("26.4"), true);
    try testing.expect(p.withheld);
    try testing.expect(p.units.eql(Units.initOne(.simd)));
    try testing.expect(p.chip.contains(.matrix_g17));
    try testing.expect(!p.osTooOldFor(.matrix_g17));
}

test "device: an OS version reads major and minor, and clamps minor to 0 when major is 0" {
    try testing.expectEqual(Os{ .major = 26, .minor = 0 }, Os.parse("26"));
    try testing.expectEqual(Os{ .major = 26, .minor = 2 }, Os.parse("26.2.1"));
    try testing.expectEqual(Os{ .major = 0, .minor = 0 }, Os.parse("x.5"));
    try testing.expectEqual(Os{ .major = 0, .minor = 0 }, Os.parse("0.5"));
    try testing.expectEqual(Os{ .major = 26, .minor = 0 }, Os.parse("26.x"));
    try testing.expectEqual(Os{ .major = 0, .minor = 0 }, Os.parse(""));
    try testing.expect(Os.parse("26.2").atLeast(26, 2));
    try testing.expect(Os.parse("26.4.1").atLeast(26, 2));
    try testing.expect(Os.parse("27").atLeast(26, 2));
    try testing.expect(!Os.parse("26.1").atLeast(26, 2));
    try testing.expect(!Os.parse("26").atLeast(26, 2));
    try testing.expect(!Os.parse("25.5").atLeast(26, 2));
    for ([_][]const u8{ "", "garbage", "26.x", "x.5" }) |text| try testing.expect(!Os.parse(text).atLeast(26, 2));
    try testing.expect(Os.parse("26.3").atLeast(26, 3));
    try testing.expect(!Os.parse("26.2").atLeast(26, 3));
}

test "device: a generation past the newest known keeps its units and is reported as untested" {
    const later = Profile.from("applegpu_g19s", ok_os, false);
    try testing.expect(later.has(.matrix_g17));
    try testing.expect(later.untested());
    try testing.expect(!Profile.from("applegpu_g17s", ok_os, false).untested());
}

test "device: a test's profile answers until its scope ends, and scopes nest" {
    const real = current();
    const gib: u64 = 1 << 30;
    const m1 = Profile.fromProbes(.{ .arch = "applegpu_g13c", .os = "26.6", .ram_bytes = 32 * gib, .gpu_cores = 16 });
    {
        const outer = withProfile(m1);
        defer outer.end();
        try testing.expectEqual(@as(u32, 13), current().generation);
        try testing.expectEqual(@as(u64, 32 * gib), current().ram_bytes);
        try testing.expectEqual(@as(u32, 16), current().gpu_cores);
        try testing.expect(!current().isUltra());
        {
            const inner = withProfile(Profile.fromProbes(.{ .arch = "applegpu_g17d", .os = "26.6", .ram_bytes = 256 * gib, .gpu_cores = 64 }));
            defer inner.end();
            try testing.expect(current().has(.matrix_g17));
            try testing.expect(current().isUltra());
            try testing.expectEqual(@as(u64, 256 * gib), current().ram_bytes);
            try testing.expectEqual(@as(u32, 64), current().gpu_cores);
        }
        try testing.expect(!current().has(.matrix_g17));
        try testing.expectEqual(@as(u64, 32 * gib), current().ram_bytes);
    }
    try testing.expectEqual(real.generation, current().generation);
    try testing.expectEqual(real.ram_bytes, current().ram_bytes);
    try testing.expectEqual(real.gpu_cores, current().gpu_cores);
    try testing.expect(real.units.eql(current().units));
}

test "device: on a box with a GPU the process's profile holds the generation of its name, the OS, RAM, and GPU cores" {
    var buf: [64]u8 = undefined;
    const name = archName(&buf);
    if (name.len == 0) return error.SkipZigTest;
    const p = current();
    try testing.expectEqual(parseArch(name).generation, p.generation);
    try testing.expect(p.generation >= 13);
    try testing.expect(p.os.major >= 26);
    try testing.expect(p.ram_bytes > 0);
    if (comptime builtin.os.tag == .macos) try testing.expect(p.gpu_cores > 0);
    try testing.expect(p.has(.simd));
}

test "device: the process's own profile with its units withheld keeps the chip, OS, RAM, and GPU cores" {
    const p = simdOnly();
    try testing.expect(p.withheld);
    try testing.expect(p.units.eql(Units.initOne(.simd)));
    try testing.expectEqual(current().generation, p.generation);
    try testing.expectEqual(current().ram_bytes, p.ram_bytes);
    try testing.expectEqual(current().gpu_cores, p.gpu_cores);
    try testing.expect(p.chip.eql(current().chip));
}

test "device: a thread ladder starts on its widest rung, steps down on a refusal and stops on the last" {
    var l: ThreadLadder = .{ .rungs = &.{ 1024, 512, 256 } };
    try testing.expectEqual(@as(u32, 1024), l.threads());
    try testing.expect(l.stepDown());
    try testing.expectEqual(@as(u32, 512), l.threads());
    try testing.expect(l.stepDown());
    try testing.expect(!l.hasNext());
    try testing.expect(!l.stepDown());
    try testing.expectEqual(@as(u32, 256), l.threads());
}

test "device: a test's matrix units follow forceMatrix, null leaves them, and scopes nest and end" {
    const real = current().has(.matrix_g17);
    {
        const off = forceMatrix(false);
        defer off.end();
        try testing.expect(!current().has(.matrix_g17));
        try testing.expect(current().has(.simd));
        {
            const on = forceMatrix(true);
            defer on.end();
            try testing.expect(current().has(.matrix_g17) and current().chip.contains(.matrix_g17));
            const same = forceMatrix(null);
            defer same.end();
            try testing.expect(current().has(.matrix_g17));
        }
        try testing.expect(!current().has(.matrix_g17));
    }
    try testing.expectEqual(real, current().has(.matrix_g17));
}

test "device: selector ABI gate checks canonical type encodings and rejects missing or mistyped selectors" {
    try testing.expect(canonicalEncodingMatches("@16@0:8", "@@:"));
    try testing.expect(canonicalEncodingMatches("*16@0:8", "*@:"));
    try testing.expect(canonicalEncodingMatches("v16@0:8", "v@:"));
    try testing.expect(!canonicalEncodingMatches("Q16@0:8", "@@:"));

    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    try testing.expect(!hasObjcMethod(null, "name", "@@:"));
    const gpu = MTLCreateSystemDefaultDevice() orelse return error.SkipZigTest;
    defer send(void, gpu, "release");
    try testing.expect(hasObjcMethod(gpu, "release", "v@:"));
    try testing.expect(hasObjcMethod(gpu, "architecture", "@@:"));
    try testing.expect(hasObjcMethod(gpu, "name", "@@:"));
    try testing.expect(!hasObjcMethod(gpu, "name", "Q@:"));
    try testing.expect(!hasObjcMethod(gpu, "sushiMissingSelector999", "@@:"));
}
