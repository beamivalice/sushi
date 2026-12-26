//! Pure-std + `metal_abi` comptime contract for composable Core+Hook Metal kernels and
//! unioned-SRAM horizontal multi-kernel fusion (`HorizontalSpec` + 32 B `HorizontalGridParams`).
//!
//! Zero runtime framework, zero mutable globals, and zero default fields on contract descriptors:
//! - `assertNoDefaultFields` enforces that every field of `TileSpec`, `FcBudget`, `CoreContract`,
//!   `HookContract`, and `HorizontalArm` is stated explicitly.
//! - `validateComposed` / `bindComposed` validate stage/interface/role/exec/TG/buffer/FC/`metal_abi`
//!   invariants at comptime and mint an unforgeable opaque-sealed `ComposeToken` (`@ptrFromInt`,
//!   mirroring `src/expert_bias/contract.zig`).
//! - `HorizontalSpec(A, B)` promotes runtime `error.FuseThreadsDiffer` to a compile error, enforces
//!   `@max(TG_A, TG_B) <= 32768` and `buffers <= 31`, and emits C++ `namespace h_a`/`h_b` +
//!   `union TgUnion` + `metal_abi.mslStruct(HorizontalGridParams, "HorizontalGridParams")` +
//!   TG-uniform dispatch on `threadgroup_position_in_grid.x`.
const std = @import("std");
const metal_abi_mod = @import("metal_abi.zig");

/// Apple Silicon threadgroup memory hardware ceiling (32 KiB).
pub const max_tg_bytes: u32 = 32 * 1024;
/// Apple Metal compute buffer binding table ceiling (`[[buffer(0..30)]]`).
pub const max_buffer_slots: u8 = 31;
/// Apple Silicon maximum threads per threadgroup.
pub const max_threads_per_tg: u16 = 1024;
/// Apple Silicon SIMD-group width.
pub const simd_width: u16 = 32;
/// Shared Sushi `metallib_spec` function-constant pools (`FC_I0..47`, `FC_B0..15`).
pub const max_fc_ints_total: u8 = 48;
pub const max_fc_bools_total: u8 = 16;
/// Trellis-pinned FC reservations (`34..47` ints = 14, `59..63` bools = 5).
pub const trellis_pinned_fc_ints: u8 = 14;
pub const trellis_pinned_fc_bools: u8 = 5;

/// Returns true if any field of struct `T` declares a default value.
pub fn hasDefaultField(comptime T: type) bool {
    const info = @typeInfo(T).@"struct";
    for (info.field_attrs) |fattr| {
        if (fattr.default_value_ptr != null) return true;
    }
    return false;
}

/// Comptime-enforces that struct `T` declares zero default field values.
pub fn assertNoDefaultFields(comptime T: type) void {
    comptime {
        const info = @typeInfo(T).@"struct";
        for (info.field_names, info.field_attrs) |fname, fattr| {
            if (fattr.default_value_ptr != null) {
                @compileError("metal_compose: descriptor `" ++ @typeName(T) ++ "` field `" ++ fname ++ "` must not have a default value");
            }
        }
    }
}

pub const CoreRole = enum(u8) {
    gemv_decode,
    gemm_prefill,
    moe_pair,
    moe_down,
    norm_quant,
    attn_decode,
};

pub const ExecUnit = enum(u8) {
    simd,
    nax,
};

pub const HookStage = enum(u8) {
    prologue,
    weight_decode,
    epilogue,
};

/// Typed boundary connecting a core kernel to a prologue, weight-decode, or epilogue hook.
pub const HookIface = enum(u8) {
    none,
    input_tile_f32,
    input_tile_bf16,
    input_tile_f16,
    weight_tile_bf16,
    weight_tile_f16,
    acc_vec_f32,
    acc_tile_f32,
    acc_tile_post_barrier,
};

pub const DType = enum(u8) {
    f16,
    bf16,
    f32,
    i8,
    u8,
    u16,
    u32,
};

pub const DTypeMask = struct {
    bits: u16,

    pub fn of(comptime dtypes: []const DType) DTypeMask {
        return comptime blk: {
            var b: u16 = 0;
            for (dtypes) |d| b |= (@as(u16, 1) << @as(u4, @intCast(@backingInt(d))));
            break :blk .{ .bits = b };
        };
    }

    pub fn contains(self: DTypeMask, d: DType) bool {
        return (self.bits & (@as(u16, 1) << @as(u4, @intCast(@backingInt(d))))) != 0;
    }

    pub fn isEmpty(self: DTypeMask) bool {
        return self.bits == 0;
    }
};

pub const RoleMask = struct {
    bits: u16,

    pub const all: RoleMask = of(std.enums.values(CoreRole));

    pub fn of(comptime roles: []const CoreRole) RoleMask {
        return comptime blk: {
            var b: u16 = 0;
            for (roles) |r| b |= (@as(u16, 1) << @as(u4, @intCast(@backingInt(r))));
            break :blk .{ .bits = b };
        };
    }

    pub fn contains(self: RoleMask, role: CoreRole) bool {
        return (self.bits & (@as(u16, 1) << @as(u4, @intCast(@backingInt(role))))) != 0;
    }

    pub fn isEmpty(self: RoleMask) bool {
        return self.bits == 0;
    }
};

pub const ExecMask = struct {
    bits: u8,

    pub const both: ExecMask = of(&.{ .simd, .nax });

    pub fn of(comptime units: []const ExecUnit) ExecMask {
        return comptime blk: {
            var b: u8 = 0;
            for (units) |u| b |= (@as(u8, 1) << @as(u3, @intCast(@backingInt(u))));
            break :blk .{ .bits = b };
        };
    }

    pub fn contains(self: ExecMask, unit: ExecUnit) bool {
        return (self.bits & (@as(u8, 1) << @as(u3, @intCast(@backingInt(unit))))) != 0;
    }

    pub fn isEmpty(self: ExecMask) bool {
        return self.bits == 0;
    }
};

pub const TileSpec = struct {
    bm: u16,
    bn: u16,
    bk: u16,
    nsg: u8,
    threads_per_tg: u16,
    tg_bytes_cap: u32,
};

pub const FcBudget = struct {
    max_ints: u8,
    max_bools: u8,
};

/// Non-defaulted comptime contract for a composable compute core kernel.
pub const CoreContract = struct {
    name: []const u8,
    role: CoreRole,
    exec_unit: ExecUnit,
    tile: TileSpec,
    acc_dtype: DTypeMask,
    in_dtypes: DTypeMask,
    out_dtypes: DTypeMask,
    prologue_iface: HookIface,
    epilogue_iface: HookIface,
    params_type: ?type,
    inputs_len: u8,
    outputs_len: u8,
    uses_trellis_fc: bool,
    fc_budget: FcBudget,
};

/// Non-defaulted comptime contract for a prologue, weight-decode, or epilogue hook.
pub const HookContract = struct {
    name: []const u8,
    stage: HookStage,
    iface: HookIface,
    allowed_roles: RoleMask,
    allowed_exec: ExecMask,
    extra_tg_bytes: u32,
    extra_buffers: u8,
    extra_fc_ints: u8,
    extra_fc_bools: u8,
    params_type: ?type,
};

/// Non-defaulted comptime descriptor for one arm of a horizontally fused kernel (`HorizontalSpec`).
pub const HorizontalArm = struct {
    name: []const u8,
    exec_unit: ExecUnit,
    threads_per_tg: u16,
    tg_bytes: u32,
    buffers: u8,
    tg_struct_decl: []const u8,
    body_fn_name: []const u8,
    body_source: []const u8,
};

comptime {
    assertNoDefaultFields(DTypeMask);
    assertNoDefaultFields(RoleMask);
    assertNoDefaultFields(ExecMask);
    assertNoDefaultFields(TileSpec);
    assertNoDefaultFields(FcBudget);
    assertNoDefaultFields(CoreContract);
    assertNoDefaultFields(HookContract);
    assertNoDefaultFields(HorizontalArm);
}

/// Convenience builder for a zero-overhead identity hook matching `stage` and `iface`.
pub fn identityHook(
    comptime name: []const u8,
    comptime stage: HookStage,
    comptime iface: HookIface,
) HookContract {
    comptime {
        if (iface == .none) {
            @compileError("metal_compose.identityHook: `iface` must not be `.none` (pass `null` for cores with `.none` hook interface)");
        }
    }
    return .{
        .name = name,
        .stage = stage,
        .iface = iface,
        .allowed_roles = RoleMask.all,
        .allowed_exec = ExecMask.both,
        .extra_tg_bytes = 0,
        .extra_buffers = 0,
        .extra_fc_ints = 0,
        .extra_fc_bools = 0,
        .params_type = null,
    };
}

/// Private opaque seal type with zero mutable globals (`@ptrFromInt` constant tag matching
/// `src/expert_bias/contract.zig`), preventing external forgery across `-Dunits=false|true`.
const Seal = opaque {};
const composed_seal: *const Seal = @ptrFromInt(0x5355_5348_495F_434D); // "SUSHI_CM"

/// Sealed comptime witness proving a `(Core, Prologue, Epilogue)` composition passed all checks.
pub const ComposeToken = struct {
    _compose_seal: *const Seal,
    core_name: []const u8,
    prologue_name: []const u8,
    epilogue_name: []const u8,
    exec_unit: ExecUnit,
    threads_per_tg: u16,
    total_tg_bytes: u32,
    total_buffers: u8,
    total_fc_ints: u8,
    total_fc_bools: u8,

    pub fn isValid(self: ComposeToken) bool {
        return self._compose_seal == composed_seal;
    }

    pub fn eql(self: ComposeToken, other: ComposeToken) bool {
        return self._compose_seal == other._compose_seal and
            std.mem.eql(u8, self.core_name, other.core_name) and
            std.mem.eql(u8, self.prologue_name, other.prologue_name) and
            std.mem.eql(u8, self.epilogue_name, other.epilogue_name) and
            self.exec_unit == other.exec_unit and
            self.threads_per_tg == other.threads_per_tg and
            self.total_tg_bytes == other.total_tg_bytes and
            self.total_buffers == other.total_buffers and
            self.total_fc_ints == other.total_fc_ints and
            self.total_fc_bools == other.total_fc_bools;
    }
};

fn validateParamsType(comptime P: ?type, comptime owner: []const u8) ?[]const u8 {
    const T = P orelse return null;
    if (@typeInfo(T) != .@"struct") {
        return "metal_compose: " ++ owner ++ ".params_type `" ++ @typeName(T) ++ "` must be a metal_abi extern struct";
    }
    if (metal_abi_mod.constantTypeError(T)) |err_msg| return err_msg;
    return metal_abi_mod.structValidationError(T);
}

fn validateHookSlot(
    comptime core: CoreContract,
    comptime hook_opt: ?HookContract,
    comptime expected_stage: HookStage,
    comptime expected_iface: HookIface,
) ?[]const u8 {
    const hook = hook_opt orelse {
        if (expected_iface != .none) {
            return std.fmt.comptimePrint(
                "metal_compose: core `{s}` requires a `{s}` hook with iface `{s}` (got null; pass an explicit hook or identityHook)",
                .{ core.name, @tagName(expected_stage), @tagName(expected_iface) },
            );
        }
        return null;
    };
    if (expected_iface == .none) {
        return std.fmt.comptimePrint(
            "metal_compose: core `{s}` declares `{s}_iface = .none` and does not accept hook `{s}`",
            .{ core.name, @tagName(expected_stage), hook.name },
        );
    }
    if (hook.name.len == 0) {
        return "metal_compose: hook name must be non-empty";
    }
    if (hook.stage != expected_stage) {
        return std.fmt.comptimePrint(
            "metal_compose: hook `{s}` has stage `{s}` in `{s}` slot of core `{s}`",
            .{ hook.name, @tagName(hook.stage), @tagName(expected_stage), core.name },
        );
    }
    if (hook.iface != expected_iface) {
        return std.fmt.comptimePrint(
            "metal_compose: hook `{s}` iface `{s}` does not match core `{s}` {s}_iface `{s}`",
            .{ hook.name, @tagName(hook.iface), core.name, @tagName(expected_stage), @tagName(expected_iface) },
        );
    }
    if (!hook.allowed_roles.contains(core.role)) {
        return std.fmt.comptimePrint(
            "metal_compose: hook `{s}` does not allow core `{s}` role `{s}`",
            .{ hook.name, core.name, @tagName(core.role) },
        );
    }
    if (!hook.allowed_exec.contains(core.exec_unit)) {
        return std.fmt.comptimePrint(
            "metal_compose: hook `{s}` does not allow core `{s}` exec_unit `{s}`",
            .{ hook.name, core.name, @tagName(core.exec_unit) },
        );
    }
    if (validateParamsType(hook.params_type, hook.name)) |err_msg| return err_msg;
    return null;
}

/// Validates a `(Core, Prologue, Epilogue)` composition and returns `null` if sound or an exact
/// diagnostic error string explaining which contract invariant failed.
pub fn composedValidationError(
    comptime core: CoreContract,
    comptime prologue: ?HookContract,
    comptime epilogue: ?HookContract,
) ?[]const u8 {
    comptime {
        if (core.name.len == 0) return "metal_compose: core.name must be non-empty";
        if (core.tile.bm == 0 or core.tile.bn == 0 or core.tile.bk == 0) {
            return "metal_compose: core `" ++ core.name ++ "` tile dimensions (bm, bn, bk) must be > 0";
        }
        if (core.tile.nsg == 0 or core.tile.threads_per_tg == 0) {
            return "metal_compose: core `" ++ core.name ++ "` tile nsg and threads_per_tg must be > 0";
        }
        if (core.tile.threads_per_tg > max_threads_per_tg) {
            return std.fmt.comptimePrint(
                "metal_compose: core `{s}` threads_per_tg {d} exceeds Apple Silicon cap {d}",
                .{ core.name, core.tile.threads_per_tg, max_threads_per_tg },
            );
        }
        const expected_threads: u16 = @as(u16, core.tile.nsg) * simd_width;
        if (core.tile.threads_per_tg != expected_threads) {
            return std.fmt.comptimePrint(
                "metal_compose: core `{s}` threads_per_tg {d} != nsg ({d}) * 32 ({d})",
                .{ core.name, core.tile.threads_per_tg, core.tile.nsg, expected_threads },
            );
        }
        if (core.acc_dtype.isEmpty() or core.in_dtypes.isEmpty() or core.out_dtypes.isEmpty()) {
            return "metal_compose: core `" ++ core.name ++ "` acc_dtype, in_dtypes, and out_dtypes masks must be non-empty";
        }

        const avail_fc_ints: u8 = if (core.uses_trellis_fc) max_fc_ints_total - trellis_pinned_fc_ints else max_fc_ints_total;
        const avail_fc_bools: u8 = if (core.uses_trellis_fc) max_fc_bools_total - trellis_pinned_fc_bools else max_fc_bools_total;
        if (core.fc_budget.max_ints > avail_fc_ints or core.fc_budget.max_bools > avail_fc_bools) {
            return std.fmt.comptimePrint(
                "metal_compose: core `{s}` fc_budget ({d} ints, {d} bools) exceeds available pool ({d} ints, {d} bools)",
                .{ core.name, core.fc_budget.max_ints, core.fc_budget.max_bools, avail_fc_ints, avail_fc_bools },
            );
        }
        if (validateParamsType(core.params_type, core.name)) |err_msg| return err_msg;

        if (validateHookSlot(core, prologue, .prologue, core.prologue_iface)) |err_msg| return err_msg;
        if (validateHookSlot(core, epilogue, .epilogue, core.epilogue_iface)) |err_msg| return err_msg;

        const p_tg: u64 = if (prologue) |h| h.extra_tg_bytes else 0;
        const e_tg: u64 = if (epilogue) |h| h.extra_tg_bytes else 0;
        const total_tg: u64 = @as(u64, core.tile.tg_bytes_cap) + p_tg + e_tg;
        if (total_tg > max_tg_bytes) {
            return std.fmt.comptimePrint(
                "metal_compose: `{s}` total threadgroup memory {d} B exceeds {d} B cap",
                .{ core.name, total_tg, max_tg_bytes },
            );
        }

        const p_bufs: u16 = if (prologue) |h| @as(u16, h.extra_buffers) + @intFromBool(h.params_type != null) else 0;
        const e_bufs: u16 = if (epilogue) |h| @as(u16, h.extra_buffers) + @intFromBool(h.params_type != null) else 0;
        const total_bufs: u16 = @as(u16, core.inputs_len) + @as(u16, core.outputs_len) + @intFromBool(core.params_type != null) + p_bufs + e_bufs;
        if (total_bufs > max_buffer_slots) {
            return std.fmt.comptimePrint(
                "metal_compose: `{s}` total buffer slots {d} exceeds Metal limit {d}",
                .{ core.name, total_bufs, max_buffer_slots },
            );
        }

        const p_fci: u16 = if (prologue) |h| h.extra_fc_ints else 0;
        const e_fci: u16 = if (epilogue) |h| h.extra_fc_ints else 0;
        if (p_fci + e_fci > core.fc_budget.max_ints) {
            return std.fmt.comptimePrint(
                "metal_compose: `{s}` hook int FCs {d} exceed fc_budget.max_ints {d}",
                .{ core.name, p_fci + e_fci, core.fc_budget.max_ints },
            );
        }

        const p_fcb: u16 = if (prologue) |h| h.extra_fc_bools else 0;
        const e_fcb: u16 = if (epilogue) |h| h.extra_fc_bools else 0;
        if (p_fcb + e_fcb > core.fc_budget.max_bools) {
            return std.fmt.comptimePrint(
                "metal_compose: `{s}` hook bool FCs {d} exceed fc_budget.max_bools {d}",
                .{ core.name, p_fcb + e_fcb, core.fc_budget.max_bools },
            );
        }

        return null;
    }
}

/// Comptime-validates a `(Core, Prologue, Epilogue)` composition; fails compilation on any violation.
pub fn validateComposed(
    comptime core: CoreContract,
    comptime prologue: ?HookContract,
    comptime epilogue: ?HookContract,
) void {
    comptime {
        if (composedValidationError(core, prologue, epilogue)) |msg| @compileError(msg);
    }
}

/// Validates a `(Core, Prologue, Epilogue)` composition at comptime and mints a sealed `ComposeToken`.
pub fn bindComposed(
    comptime core: CoreContract,
    comptime prologue: ?HookContract,
    comptime epilogue: ?HookContract,
) ComposeToken {
    comptime {
        validateComposed(core, prologue, epilogue);
        const p_tg: u32 = if (prologue) |h| h.extra_tg_bytes else 0;
        const e_tg: u32 = if (epilogue) |h| h.extra_tg_bytes else 0;
        const p_bufs: u8 = if (prologue) |h| h.extra_buffers + @intFromBool(h.params_type != null) else 0;
        const e_bufs: u8 = if (epilogue) |h| h.extra_buffers + @intFromBool(h.params_type != null) else 0;
        const total_bufs: u8 = core.inputs_len + core.outputs_len + @intFromBool(core.params_type != null) + p_bufs + e_bufs;
        const total_fci: u8 = (if (prologue) |h| h.extra_fc_ints else 0) + (if (epilogue) |h| h.extra_fc_ints else 0);
        const total_fcb: u8 = (if (prologue) |h| h.extra_fc_bools else 0) + (if (epilogue) |h| h.extra_fc_bools else 0);
        return .{
            ._compose_seal = composed_seal,
            .core_name = core.name,
            .prologue_name = if (prologue) |h| h.name else "none",
            .epilogue_name = if (epilogue) |h| h.name else "none",
            .exec_unit = core.exec_unit,
            .threads_per_tg = core.tile.threads_per_tg,
            .total_tg_bytes = core.tile.tg_bytes_cap + p_tg + e_tg,
            .total_buffers = total_bufs,
            .total_fc_ints = total_fci,
            .total_fc_bools = total_fcb,
        };
    }
}

/// Comptime check proving `tok` was minted by `bindComposed(core, prologue, epilogue)`.
pub fn verifyComposed(
    comptime core: CoreContract,
    comptime prologue: ?HookContract,
    comptime epilogue: ?HookContract,
    comptime tok: ComposeToken,
) void {
    comptime {
        const expected = bindComposed(core, prologue, epilogue);
        if (!tok.isValid() or !tok.eql(expected)) {
            @compileError("metal_compose: `ComposeToken` must be minted via `metal_compose.bindComposed(core, prologue, epilogue)`");
        }
    }
}

pub const ComposedMslOpts = struct {
    core_params_name: []const u8 = "",
    prologue_params_name: []const u8 = "",
    epilogue_params_name: []const u8 = "",
    prologue_policy_name: []const u8 = "ProloguePolicy",
    epilogue_policy_name: []const u8 = "EpiloguePolicy",
    prologue_policy_body: []const u8 = "",
    epilogue_policy_body: []const u8 = "",
};

fn defaultParamsName(comptime P: type, comptime explicit: []const u8) []const u8 {
    if (explicit.len > 0) return explicit;
    if (@hasDecl(P, "metal_abi_name")) return P.metal_abi_name;
    const full = @typeName(P);
    return if (std.mem.lastIndexOfScalar(u8, full, '.')) |dot| full[dot + 1 ..] else full;
}

fn isValidMslIdent(comptime s: []const u8) bool {
    if (s.len == 0) return false;
    if (!(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s[1..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

/// Emits zero-overhead Metal C++ `static inline` policy glue plus `metal_abi.mslStruct(...)`
/// declarations (with `sizeof`/`alignof`/`__builtin_offsetof` `static_assert`s) for any
/// `.generated` `params_type` on `core`, `prologue`, or `epilogue`. Deduplicates identical
/// `params_type` structs across slots and rejects name collisions across distinct types.
pub fn emitComposedMsl(
    comptime core: CoreContract,
    comptime prologue: ?HookContract,
    comptime epilogue: ?HookContract,
    comptime opts: ComposedMslOpts,
) []const u8 {
    comptime {
        validateComposed(core, prologue, epilogue);
        if (prologue != null and !isValidMslIdent(opts.prologue_policy_name)) {
            @compileError("metal_compose.emitComposedMsl: invalid `prologue_policy_name` identifier `" ++ opts.prologue_policy_name ++ "`");
        }
        if (epilogue != null and !isValidMslIdent(opts.epilogue_policy_name)) {
            @compileError("metal_compose.emitComposedMsl: invalid `epilogue_policy_name` identifier `" ++ opts.epilogue_policy_name ++ "`");
        }
        if (prologue != null and epilogue != null and std.mem.eql(u8, opts.prologue_policy_name, opts.epilogue_policy_name)) {
            @compileError("metal_compose.emitComposedMsl: `prologue_policy_name` and `epilogue_policy_name` must differ (`" ++ opts.prologue_policy_name ++ "`)");
        }

        const ParamEntry = struct { ty: type, name: []const u8 };
        var emitted: [3]ParamEntry = undefined;
        var n_emitted: usize = 0;

        var out: []const u8 = "";
        const Slot = struct { ty: ?type, name: []const u8 };
        const slots = [_]Slot{
            .{ .ty = core.params_type, .name = opts.core_params_name },
            .{ .ty = if (prologue) |h| h.params_type else null, .name = opts.prologue_params_name },
            .{ .ty = if (epilogue) |h| h.params_type else null, .name = opts.epilogue_params_name },
        };
        for (slots) |slot| {
            if (slot.ty) |P| {
                if (P.metal_abi == .generated) {
                    const msl_name = defaultParamsName(P, slot.name);
                    if (!isValidMslIdent(msl_name)) {
                        @compileError("metal_compose.emitComposedMsl: invalid MSL struct name `" ++ msl_name ++ "`");
                    }
                    var already_emitted = false;
                    for (emitted[0..n_emitted]) |prev| {
                        const same_name = std.mem.eql(u8, prev.name, msl_name);
                        if (prev.ty == P and same_name) {
                            already_emitted = true;
                            break;
                        }
                        if (same_name) {
                            @compileError("metal_compose.emitComposedMsl: duplicate MSL struct name `" ++ msl_name ++ "` for distinct Zig types");
                        }
                    }
                    if (!already_emitted) {
                        emitted[n_emitted] = .{ .ty = P, .name = msl_name };
                        n_emitted += 1;
                        out = out ++ metal_abi_mod.mslStruct(P, msl_name);
                    }
                }
            }
        }
        if (prologue != null) {
            out = out ++ "struct " ++ opts.prologue_policy_name ++ " {\n";
            if (opts.prologue_policy_body.len > 0) {
                out = out ++ opts.prologue_policy_body;
                if (opts.prologue_policy_body[opts.prologue_policy_body.len - 1] != '\n') out = out ++ "\n";
            } else {
                out = out ++ "    template<typename T> __attribute__((always_inline)) static inline T apply(T v) { return v; }\n";
            }
            out = out ++ "};\n";
        }
        if (epilogue != null) {
            out = out ++ "struct " ++ opts.epilogue_policy_name ++ " {\n";
            if (opts.epilogue_policy_body.len > 0) {
                out = out ++ opts.epilogue_policy_body;
                if (opts.epilogue_policy_body[opts.epilogue_policy_body.len - 1] != '\n') out = out ++ "\n";
            } else {
                out = out ++ "    template<typename T> __attribute__((always_inline)) static inline T apply(T v) { return v; }\n";
            }
            out = out ++ "};\n";
        }
        return out;
    }
}

/// Shared 32-byte Metal constant buffer driving TG-uniform horizontal multi-kernel dispatch
/// (zero arena tensor allocation, zero FC slots, single PSO across all grid widths).
pub const HorizontalGridParams = extern struct {
    pub const metal_abi: metal_abi_mod.ParamsTag = .generated;
    ax: u32 = 0,
    ay: u32 = 0,
    bx: u32 = 0,
    by: u32 = 0,
    na: u32 = 0,
    nb: u32 = 0,
    b_first: u32 = 0,
    _pad: u32 = 0,

    pub fn init(ax: u32, ay: u32, bx: u32, by: u32, b_first: bool) HorizontalGridParams {
        return .{
            .ax = ax,
            .ay = ay,
            .bx = bx,
            .by = by,
            .na = ax * ay,
            .nb = bx * by,
            .b_first = @intFromBool(b_first),
            ._pad = 0,
        };
    }

    pub fn totalThreadgroups(self: HorizontalGridParams) u32 {
        return self.na + self.nb;
    }
};

comptime {
    metal_abi_mod.validateStruct(HorizontalGridParams);
    if (@sizeOf(HorizontalGridParams) != 32) {
        @compileError("HorizontalGridParams must be exactly 32 bytes");
    }
}

/// Builds a `HorizontalArm` from a sealed `ComposeToken`, carrying its verified exec unit,
/// threadgroup width, TG SRAM size, and buffer slot count.
pub fn armFromToken(
    comptime tok: ComposeToken,
    comptime tg_struct_decl: []const u8,
    comptime body_fn_name: []const u8,
    comptime body_source: []const u8,
) HorizontalArm {
    comptime {
        if (!tok.isValid()) @compileError("metal_compose.armFromToken: ComposeToken seal is invalid");
        return .{
            .name = tok.core_name,
            .exec_unit = tok.exec_unit,
            .threads_per_tg = tok.threads_per_tg,
            .tg_bytes = tok.total_tg_bytes,
            .buffers = tok.total_buffers,
            .tg_struct_decl = tg_struct_decl,
            .body_fn_name = body_fn_name,
            .body_source = body_source,
        };
    }
}

/// Validates a horizontal 2-arm fusion pair `(a, b)` and returns `null` when sound or an exact
/// compile-error string identifying the violation (`exec_unit`, `threads_per_tg`, unioned TG SRAM,
/// or buffer slots including the 1 `HorizontalGridParams` constant buffer).
pub fn horizontalValidationError(comptime a: HorizontalArm, comptime b: HorizontalArm) ?[]const u8 {
    comptime {
        if (!isValidMslIdent(a.name) or !isValidMslIdent(b.name)) {
            return "metal_compose: horizontal arm names must be valid non-empty Metal identifiers";
        }
        if (!isValidMslIdent(a.body_fn_name) or !isValidMslIdent(b.body_fn_name)) {
            return "metal_compose: horizontal arm body_fn_name must be a valid non-empty Metal identifier";
        }
        if (a.tg_struct_decl.len > 0 and a.tg_bytes == 0) {
            return "metal_compose: horizontal arm `" ++ a.name ++ "` declares non-empty tg_struct_decl with tg_bytes == 0";
        }
        if (b.tg_struct_decl.len > 0 and b.tg_bytes == 0) {
            return "metal_compose: horizontal arm `" ++ b.name ++ "` declares non-empty tg_struct_decl with tg_bytes == 0";
        }
        if (a.exec_unit != b.exec_unit) {
            return std.fmt.comptimePrint(
                "metal_compose: horizontal arms `{s}` ({s}) and `{s}` ({s}) have mismatched exec_unit",
                .{ a.name, @tagName(a.exec_unit), b.name, @tagName(b.exec_unit) },
            );
        }
        if (a.threads_per_tg == 0 or a.threads_per_tg > max_threads_per_tg or (a.threads_per_tg % simd_width) != 0) {
            return std.fmt.comptimePrint(
                "metal_compose: horizontal arm `{s}` threads_per_tg {d} must be a non-zero multiple of {d} <= {d}",
                .{ a.name, a.threads_per_tg, simd_width, max_threads_per_tg },
            );
        }
        if (a.threads_per_tg != b.threads_per_tg) {
            return std.fmt.comptimePrint(
                "metal_compose: FuseThreadsDiffer: horizontal arms `{s}` ({d} threads/tg) and `{s}` ({d} threads/tg) must match",
                .{ a.name, a.threads_per_tg, b.name, b.threads_per_tg },
            );
        }
        const union_tg = @max(a.tg_bytes, b.tg_bytes);
        if (union_tg > max_tg_bytes) {
            return std.fmt.comptimePrint(
                "metal_compose: horizontal union TG SRAM max({d}, {d}) = {d} B exceeds {d} B cap",
                .{ a.tg_bytes, b.tg_bytes, union_tg, max_tg_bytes },
            );
        }
        const total_bufs: u16 = @as(u16, a.buffers) + @as(u16, b.buffers) + 1;
        if (total_bufs > max_buffer_slots) {
            return std.fmt.comptimePrint(
                "metal_compose: horizontal buffer slots {d} + {d} + 1 (HorizontalGridParams) = {d} exceeds Metal limit {d}",
                .{ a.buffers, b.buffers, total_bufs, max_buffer_slots },
            );
        }
        return null;
    }
}

pub fn validateHorizontal(comptime a: HorizontalArm, comptime b: HorizontalArm) void {
    comptime {
        if (horizontalValidationError(a, b)) |msg| @compileError(msg);
    }
}

fn ensureNewline(comptime s: []const u8) []const u8 {
    if (s.len == 0) return "";
    return if (s[s.len - 1] == '\n') s else s ++ "\n";
}

/// Comptime-validated horizontal 2-arm fusion specification emitting an isolated pair namespace
/// containing C++ `namespace h_a` / `namespace h_b`, unioned threadgroup SRAM (`union TgUnion`),
/// `static_assert` TG budget checks, include-guarded `HorizontalGridParams`, and TG-uniform dispatch.
pub fn HorizontalSpec(comptime a: HorizontalArm, comptime b: HorizontalArm) type {
    comptime validateHorizontal(a, b);
    return struct {
        pub const arm_a: HorizontalArm = a;
        pub const arm_b: HorizontalArm = b;
        pub const pair_ns: []const u8 = "hz_" ++ a.name ++ "__" ++ b.name;
        pub const exec_unit: ExecUnit = a.exec_unit;
        pub const threads_per_tg: u16 = a.threads_per_tg;
        pub const union_tg_bytes: u32 = @max(a.tg_bytes, b.tg_bytes);
        pub const total_buffers: u8 = a.buffers + b.buffers + 1;
        pub const params_slot: u8 = a.buffers + b.buffers;

        /// Emits include-guarded `HorizontalGridParams` (+ `static_assert`s) and an isolated
        /// `namespace hz_<a>__<b>` containing `h_a`, `h_b`, `union TgUnion` (`max(TG_A, TG_B)`),
        /// and Metal compile-time `sizeof` assertions against declared `tg_bytes` and `32 KiB`.
        pub fn mslHeader() []const u8 {
            comptime {
                const tg_a = if (a.tg_struct_decl.len > 0) ensureNewline(a.tg_struct_decl) else "struct Tg { uchar _unused; };\n";
                const tg_b = if (b.tg_struct_decl.len > 0) ensureNewline(b.tg_struct_decl) else "struct Tg { uchar _unused; };\n";
                const assert_a = if (a.tg_struct_decl.len > 0)
                    std.fmt.comptimePrint("static_assert(sizeof(h_a::Tg) <= {d}, \"h_a::Tg exceeds HorizontalArm.tg_bytes\");\n", .{a.tg_bytes})
                else
                    "";
                const assert_b = if (b.tg_struct_decl.len > 0)
                    std.fmt.comptimePrint("static_assert(sizeof(h_b::Tg) <= {d}, \"h_b::Tg exceeds HorizontalArm.tg_bytes\");\n", .{b.tg_bytes})
                else
                    "";
                const union_cap: u32 = @max(union_tg_bytes, 1);
                const assert_u = std.fmt.comptimePrint(
                    "static_assert(sizeof(TgUnion) <= {d}, \"TgUnion exceeds declared union_tg_bytes\");\n" ++
                        "static_assert(sizeof(TgUnion) <= {d}, \"TgUnion exceeds 32 KiB hardware threadgroup memory cap\");\n",
                    .{ union_cap, max_tg_bytes },
                );
                return "#ifndef SUSHI_HORIZONTAL_GRID_PARAMS_DEFINED\n" ++
                    "#define SUSHI_HORIZONTAL_GRID_PARAMS_DEFINED\n" ++
                    metal_abi_mod.mslStruct(HorizontalGridParams, "HorizontalGridParams") ++
                    "#endif\n" ++
                    "namespace " ++ pair_ns ++ " {\n" ++
                    "namespace h_a {\n" ++ tg_a ++ ensureNewline(a.body_source) ++ "} // namespace h_a\n" ++
                    "namespace h_b {\n" ++ tg_b ++ ensureNewline(b.body_source) ++ "} // namespace h_b\n" ++
                    "union TgUnion {\n" ++
                    "    h_a::Tg a;\n" ++
                    "    h_b::Tg b;\n" ++
                    "};\n" ++
                    assert_a ++ assert_b ++ assert_u ++
                    "} // namespace " ++ pair_ns ++ "\n";
            }
        }

        /// Emits a TG-uniform horizontal kernel entry point dispatching on `threadgroup_position_in_grid.x`
        /// using `HorizontalGridParams` bound at `[[buffer(params_slot)]]`.
        pub fn mslKernel(
            comptime kernel_name: []const u8,
            comptime buffer_args_decl: []const u8,
            comptime call_a_args: []const u8,
            comptime call_b_args: []const u8,
        ) []const u8 {
            comptime {
                if (!isValidMslIdent(kernel_name)) {
                    @compileError("metal_compose.HorizontalSpec.mslKernel: invalid `kernel_name` identifier `" ++ kernel_name ++ "`");
                }
                const comma = if (buffer_args_decl.len > 0) ",\n" else "";
                const a_tail = if (call_a_args.len > 0) ", " ++ call_a_args else "";
                const b_tail = if (call_b_args.len > 0) ", " ++ call_b_args else "";
                return std.fmt.comptimePrint(
                    \\[[kernel]] void {s}(
                    \\{s}{s}    const constant HorizontalGridParams& hgrid [[buffer({d})]],
                    \\    uint tgid [[threadgroup_position_in_grid]],
                    \\    uint tid [[thread_index_in_threadgroup]]
                    \\) {{
                    \\    using namespace {s};
                    \\    threadgroup TgUnion tg;
                    \\    const bool run_b = hgrid.b_first ? (tgid < hgrid.nb) : (tgid >= hgrid.na);
                    \\    if (!run_b) {{
                    \\        const uint local_tg = hgrid.b_first ? (tgid - hgrid.nb) : tgid;
                    \\        if (hgrid.ax == 0u || local_tg >= hgrid.na) return;
                    \\        const uint2 bid = uint2(local_tg % hgrid.ax, local_tg / hgrid.ax);
                    \\        h_a::{s}(tg.a, bid, tid{s});
                    \\    }} else {{
                    \\        const uint local_tg = hgrid.b_first ? tgid : (tgid - hgrid.na);
                    \\        if (hgrid.bx == 0u || local_tg >= hgrid.nb) return;
                    \\        const uint2 bid = uint2(local_tg % hgrid.bx, local_tg / hgrid.bx);
                    \\        h_b::{s}(tg.b, bid, tid{s});
                    \\    }}
                    \\}}
                    \\
                , .{
                    kernel_name,
                    buffer_args_decl,
                    comma,
                    params_slot,
                    pair_ns,
                    a.body_fn_name,
                    a_tail,
                    b.body_fn_name,
                    b_tail,
                });
            }
        }
    };
}

// ── Pure-Host Unit Tests ──

test "metal_compose: all contract descriptors forbid default field values" {
    const t = std.testing;
    try t.expect(!comptime hasDefaultField(DTypeMask));
    try t.expect(!comptime hasDefaultField(RoleMask));
    try t.expect(!comptime hasDefaultField(ExecMask));
    try t.expect(!comptime hasDefaultField(TileSpec));
    try t.expect(!comptime hasDefaultField(FcBudget));
    try t.expect(!comptime hasDefaultField(CoreContract));
    try t.expect(!comptime hasDefaultField(HookContract));
    try t.expect(!comptime hasDefaultField(HorizontalArm));

    const WithDefault = struct { a: u32, b: u32 = 0 };
    try t.expect(comptime hasDefaultField(WithDefault));
}

test "metal_compose: Core+Hook bindComposed, verifyComposed, emitComposedMsl, and negative rejections" {
    const t = std.testing;

    const ScaleParams = extern struct {
        pub const metal_abi: metal_abi_mod.ParamsTag = .generated;
        scale: f32,
        clamp_hi: f32,
    };
    const BadPadParams = extern struct {
        pub const metal_abi: metal_abi_mod.ParamsTag = .generated;
        a: u64,
        b: u32,
    };
    const UntaggedParams = extern struct {
        a: u32,
        b: u32,
    };

    const base_core: CoreContract = comptime .{
        .name = "trellis_pair_gemv",
        .role = .moe_pair,
        .exec_unit = .simd,
        .tile = .{ .bm = 1, .bn = 64, .bk = 128, .nsg = 4, .threads_per_tg = 128, .tg_bytes_cap = 8192 },
        .acc_dtype = DTypeMask.of(&.{.f32}),
        .in_dtypes = DTypeMask.of(&.{ .f16, .bf16 }),
        .out_dtypes = DTypeMask.of(&.{ .f16, .bf16 }),
        .prologue_iface = .none,
        .epilogue_iface = .acc_vec_f32,
        .params_type = null,
        .inputs_len = 5,
        .outputs_len = 1,
        .uses_trellis_fc = true,
        .fc_budget = .{ .max_ints = 4, .max_bools = 2 },
    };

    const good_epi: HookContract = comptime .{
        .name = "swiglu_clamp",
        .stage = .epilogue,
        .iface = .acc_vec_f32,
        .allowed_roles = RoleMask.of(&.{ .moe_pair, .gemv_decode }),
        .allowed_exec = ExecMask.of(&.{.simd}),
        .extra_tg_bytes = 256,
        .extra_buffers = 1,
        .extra_fc_ints = 1,
        .extra_fc_bools = 1,
        .params_type = ScaleParams,
    };

    const tok = comptime bindComposed(base_core, null, good_epi);
    comptime verifyComposed(base_core, null, good_epi, tok);
    try t.expect(tok.isValid());
    try t.expectEqualStrings("trellis_pair_gemv", tok.core_name);
    try t.expectEqualStrings("none", tok.prologue_name);
    try t.expectEqualStrings("swiglu_clamp", tok.epilogue_name);
    try t.expectEqual(@as(u32, 8448), tok.total_tg_bytes);
    try t.expectEqual(@as(u8, 8), tok.total_buffers); // 5 in + 1 out + 1 extra_buf + 1 ScaleParams
    try t.expectEqual(@as(u8, 1), tok.total_fc_ints);
    try t.expectEqual(@as(u8, 1), tok.total_fc_bools);

    const glued = comptime emitComposedMsl(base_core, null, good_epi, .{
        .epilogue_params_name = "ScaleParams",
        .epilogue_policy_name = "SwigluPolicy",
        .epilogue_policy_body = "    __attribute__((always_inline)) static inline float apply(float v, constant ScaleParams& p) { return metal::min(v * p.scale, p.clamp_hi); }",
    });
    try t.expect(std.mem.indexOf(u8, glued, "struct ScaleParams {") != null);
    try t.expect(std.mem.indexOf(u8, glued, "static_assert(sizeof(ScaleParams) == 8,") != null);
    try t.expect(std.mem.indexOf(u8, glued, "struct SwigluPolicy {") != null);

    // Identity hook works seamlessly.
    const id_epi = comptime identityHook("identity_epi", .epilogue, .acc_vec_f32);
    const id_tok = comptime bindComposed(base_core, null, id_epi);
    try t.expect(id_tok.isValid());
    try t.expectEqual(@as(u32, 8192), id_tok.total_tg_bytes);
    try t.expectEqual(@as(u8, 6), id_tok.total_buffers);

    // Negative 1: missing required epilogue hook when core.epilogue_iface != .none.
    try t.expect(comptime composedValidationError(base_core, null, null) != null);

    // Negative 2: wrong hook stage (prologue hook passed in epilogue slot).
    comptime var wrong_stage = good_epi;
    wrong_stage.stage = .prologue;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, wrong_stage).?, "stage") != null);

    // Negative 3: interface mismatch.
    comptime var wrong_iface = good_epi;
    wrong_iface.iface = .acc_tile_post_barrier;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, wrong_iface).?, "iface") != null);

    // Negative 4: disallowed core role.
    comptime var wrong_role = good_epi;
    wrong_role.allowed_roles = comptime RoleMask.of(&.{.attn_decode});
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, wrong_role).?, "role") != null);

    // Negative 5: disallowed exec_unit (NAX-only hook on SIMD core).
    comptime var wrong_exec = good_epi;
    wrong_exec.allowed_exec = comptime ExecMask.of(&.{.nax});
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, wrong_exec).?, "exec_unit") != null);

    // Negative 6: TG SRAM > 32 KiB.
    comptime var huge_tg = good_epi;
    huge_tg.extra_tg_bytes = 25000;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, huge_tg).?, "threadgroup memory") != null);

    // Negative 7: buffer slots > 31.
    comptime var huge_bufs = good_epi;
    huge_bufs.extra_buffers = 26;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, huge_bufs).?, "buffer slots") != null);

    // Negative 8: FC budget overflow (both hook > core budget and core budget > Trellis remaining pool).
    comptime var huge_fc = good_epi;
    huge_fc.extra_fc_ints = 5;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, huge_fc).?, "int FCs") != null);
    comptime var huge_core_fc = base_core;
    huge_core_fc.fc_budget.max_ints = 35; // 48 - 14 Trellis pinned = 34 max
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(huge_core_fc, null, good_epi).?, "available pool") != null);

    // Negative 9: bad params_type (implicit padding or missing metal_abi tag).
    comptime var bad_pad_hook = good_epi;
    bad_pad_hook.params_type = BadPadParams;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, bad_pad_hook).?, "implicit trailing padding") != null);
    comptime var untagged_hook = good_epi;
    untagged_hook.params_type = UntaggedParams;
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, null, untagged_hook).?, "metal_abi") != null);

    // Negative 10: bad tile threads != nsg * 32.
    comptime var bad_threads = base_core;
    bad_threads.tile.threads_per_tg = 64; // nsg=4 expects 128
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(bad_threads, null, good_epi).?, "threads_per_tg") != null);

    // Negative 11: passing a hook into a `.none` hook slot is rejected.
    const no_slot_hook: HookContract = comptime .{
        .name = "bogus_none",
        .stage = .prologue,
        .iface = .none,
        .allowed_roles = RoleMask.all,
        .allowed_exec = ExecMask.both,
        .extra_tg_bytes = 0,
        .extra_buffers = 0,
        .extra_fc_ints = 0,
        .extra_fc_bools = 0,
        .params_type = null,
    };
    try t.expect(std.mem.indexOf(u8, comptime composedValidationError(base_core, no_slot_hook, good_epi).?, ".none") != null);

    // Shared params_type across core + epilogue emits struct once (no duplicate C++ definition);
    // `.hand_verified` params_type is validated without re-emitting a vendored struct definition.
    comptime var shared_p_core = base_core;
    shared_p_core.params_type = ScaleParams;
    const dedup_msl = comptime emitComposedMsl(shared_p_core, null, good_epi, .{});
    const first_sp = std.mem.indexOf(u8, dedup_msl, "struct ScaleParams {").?;
    try t.expect(std.mem.indexOf(u8, dedup_msl[first_sp + 1 ..], "struct ScaleParams {") == null);

    const HandParams = extern struct {
        pub const metal_abi: metal_abi_mod.ParamsTag = .hand_verified;
        k: u32,
    };
    comptime var hv_core = base_core;
    hv_core.params_type = HandParams;
    const hv_msl = comptime emitComposedMsl(hv_core, null, id_epi, .{});
    try t.expect(std.mem.indexOf(u8, hv_msl, "struct HandParams") == null);
}

test "metal_compose: HorizontalGridParams 32 B layout, HorizontalSpec union TG SRAM, and FuseThreadsDiffer rejection" {
    const t = std.testing;

    try t.expectEqual(@as(usize, 32), @sizeOf(HorizontalGridParams));
    try t.expect(comptime metal_abi_mod.isAllowedConstantType(HorizontalGridParams));
    const grid_p = HorizontalGridParams.init(12, 1, 5, 1, false);
    try t.expectEqual(@as(u32, 12), grid_p.na);
    try t.expectEqual(@as(u32, 5), grid_p.nb);
    try t.expectEqual(@as(u32, 17), grid_p.totalThreadgroups());
    try t.expectEqual(@as(u32, 0), grid_p.b_first);
    try t.expectEqual(@as(u32, 0), grid_p._pad);

    const arm_a: HorizontalArm = .{
        .name = "hy4_q_a",
        .exec_unit = .simd,
        .threads_per_tg = 128,
        .tg_bytes = 20 * 1024,
        .buffers = 5,
        .tg_struct_decl = "struct Tg { float acc[512]; };",
        .body_fn_name = "run_q_a",
        .body_source = "static inline void run_q_a(threadgroup Tg& tg, uint2 bid, uint tid) { (void)tg; (void)bid; (void)tid; }",
    };
    const arm_b: HorizontalArm = .{
        .name = "hy4_kv_a",
        .exec_unit = .simd,
        .threads_per_tg = 128,
        .tg_bytes = 20 * 1024, // sum = 40 KiB (> 32 KiB!), but union max = 20 KiB (<= 32 KiB!)
        .buffers = 6,
        .tg_struct_decl = "struct Tg { half buf[1024]; };",
        .body_fn_name = "run_kv_a",
        .body_source = "static inline void run_kv_a(threadgroup Tg& tg, uint2 bid, uint tid) { (void)tg; (void)bid; (void)tid; }",
    };

    const H = HorizontalSpec(arm_a, arm_b);
    try t.expectEqual(@as(u32, 20 * 1024), H.union_tg_bytes);
    try t.expectEqual(@as(u8, 12), H.total_buffers); // 5 + 6 + 1
    try t.expectEqual(@as(u8, 11), H.params_slot);

    const hdr = comptime H.mslHeader();
    try t.expect(std.mem.indexOf(u8, hdr, "#ifndef SUSHI_HORIZONTAL_GRID_PARAMS_DEFINED\n") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "struct HorizontalGridParams {") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "static_assert(sizeof(HorizontalGridParams) == 32,") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "namespace hz_hy4_q_a__hy4_kv_a {") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "namespace h_a {") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "namespace h_b {") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "union TgUnion {\n    h_a::Tg a;\n    h_b::Tg b;\n};") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "static_assert(sizeof(h_a::Tg) <= 20480,") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "static_assert(sizeof(h_b::Tg) <= 20480,") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "static_assert(sizeof(TgUnion) <= 20480,") != null);

    const kern = comptime H.mslKernel("sushi_hy4_front_horiz", "    device float* out_a [[buffer(0)]]", "out_a", "");
    try t.expect(std.mem.indexOf(u8, kern, "const constant HorizontalGridParams& hgrid [[buffer(11)]],") != null);
    try t.expect(std.mem.indexOf(u8, kern, "using namespace hz_hy4_q_a__hy4_kv_a;") != null);
    try t.expect(std.mem.indexOf(u8, kern, "if (hgrid.ax == 0u || local_tg >= hgrid.na) return;") != null);
    try t.expect(std.mem.indexOf(u8, kern, "if (hgrid.bx == 0u || local_tg >= hgrid.nb) return;") != null);
    try t.expect(std.mem.indexOf(u8, kern, "threadgroup TgUnion tg;") != null);
    try t.expect(std.mem.indexOf(u8, kern, "h_a::run_q_a(tg.a, bid, tid, out_a);") != null);
    try t.expect(std.mem.indexOf(u8, kern, "h_b::run_kv_a(tg.b, bid, tid);") != null);

    // Rejections: mismatched exec_unit, mismatched threads_per_tg (FuseThreadsDiffer), non-SIMD threads,
    // non-empty tg_struct_decl with tg_bytes == 0, union TG > 32 KiB, buffers + 1 > 31.
    comptime var bad_exec = arm_b;
    bad_exec.exec_unit = .nax;
    try t.expect(std.mem.indexOf(u8, comptime horizontalValidationError(arm_a, bad_exec).?, "exec_unit") != null);

    comptime var bad_threads = arm_b;
    bad_threads.threads_per_tg = 256;
    try t.expect(std.mem.indexOf(u8, comptime horizontalValidationError(arm_a, bad_threads).?, "FuseThreadsDiffer") != null);

    comptime var non_simd_a = arm_a;
    non_simd_a.threads_per_tg = 48;
    comptime var non_simd_b = arm_b;
    non_simd_b.threads_per_tg = 48;
    try t.expect(std.mem.indexOf(u8, comptime horizontalValidationError(non_simd_a, non_simd_b).?, "multiple of 32") != null);

    comptime var zero_tg_with_decl = arm_b;
    zero_tg_with_decl.tg_bytes = 0;
    try t.expect(std.mem.indexOf(u8, comptime horizontalValidationError(arm_a, zero_tg_with_decl).?, "tg_bytes == 0") != null);

    comptime var bad_tg = arm_b;
    bad_tg.tg_bytes = 32 * 1024 + 16;
    try t.expect(std.mem.indexOf(u8, comptime horizontalValidationError(arm_a, bad_tg).?, "union TG SRAM") != null);

    comptime var bad_bufs = arm_b;
    bad_bufs.buffers = 26; // 5 + 26 + 1 = 32 > 31
    try t.expect(std.mem.indexOf(u8, comptime horizontalValidationError(arm_a, bad_bufs).?, "buffer slots") != null);
}
