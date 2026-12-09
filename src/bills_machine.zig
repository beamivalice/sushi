//! Temporary Wave B compatibility bridge for Track 2A (`cli_flags.zig`, `memory_bill.zig`, `settings_api.zig`).
//! Delete once Track 2A merges and updates imports to `src/billing/machine.zig` (inline the 5 vars into `billing/machine.zig`).
const std = @import("std");
const machine = @import("billing/machine.zig");

pub var gpu_floor_bytes = std.atomic.Value(u64).init(0);
pub var wired_limit_mb_override: ?u64 = null;
pub var bill_margin_override: ?u64 = null;
pub var wired_floor_logged = std.atomic.Value(bool).init(false);
pub var static_ceiling_override: ?u64 = null;

pub const BillMargin = machine.BillMargin;
pub const BillMarginSource = machine.BillMarginSource;
pub const Ceiling = machine.Ceiling;
pub const DEFAULT_BILL_MARGIN_BYTES = machine.DEFAULT_BILL_MARGIN_BYTES;
pub const WIRED_MARGIN_REFUSAL_MAX = machine.WIRED_MARGIN_REFUSAL_MAX;
pub const WireLimits = machine.WireLimits;
pub const billMarginFor = machine.billMarginFor;
pub const billMarginNow = machine.billMarginNow;
pub const ceilingNow = machine.ceilingNow;
pub const ceilingOffline = machine.ceilingOffline;
pub const metalRecommendedWorkingSet = machine.metalRecommendedWorkingSet;
pub const parseWiredMarginGib = machine.parseWiredMarginGib;
pub const relogCeiling = machine.relogCeiling;
pub const standardWiredLimitMb = machine.standardWiredLimitMb;
pub const wireLimitsCommand = machine.wireLimitsCommand;
pub const wireLimitsNow = machine.wireLimitsNow;
pub const wiredMarginRefusal = machine.wiredMarginRefusal;
