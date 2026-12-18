//! Pure data types shared across the `host.o` / `engine.o` billing boundary without pulling
//! `billing/root.zig` or `billing/static_bill.zig` implementation bodies into `host.o`.
const model_registry = @import("../model_registry.zig");
const bills_ledger = @import("ledger_plan.zig");

/// The admission bill and the headroom it is compared against, so the connection thread's
/// guard and the inference thread's evict-or-refuse decision cannot compute them differently.
pub const AdmissionBill = struct {
    needed: u64 = 0,
    available: u64 = 0,
    /// Bytes the hot prefix cache is holding. Reported in a refusal, never credited (see `reclaimable`).
    evictable: u64 = 0,
    /// The part of `evictable` an eviction can prove it will return: residency minus the
    /// largest entry (a restore pins at most one).
    reclaimable: u64 = 0,
    /// The prefill width this bill was taken at, so a refusal can name it.
    chunk: u64 = 0,
    /// A published pack of the model is smaller (`ModelConfig.smaller_pack`), which a refusal may offer.
    smaller_pack: bool = false,
    /// What `needed` nets out because the prefill takes it from the decoder pools (`lendableBytes`): a resident prefill
    /// holds up to `needed + lendable`, which the admission line names beside `needed`.
    lendable: u64 = 0,

    pub fn fits(self: AdmissionBill) bool {
        return self.needed <= self.available;
    }

    pub fn evictionCredit(self: AdmissionBill) u64 {
        return self.reclaimable;
    }

    pub fn fitsAfterEviction(self: AdmissionBill) bool {
        return self.needed <= self.available +| self.evictionCredit();
    }

    pub fn fitsOnceAlone(self: AdmissionBill, live_held: u64) bool {
        return self.needed <= self.available +| self.evictionCredit() +| live_held;
    }
};

pub const SealContext = struct {
    ctx: bills_ledger.LedgerContext,
    fits: u32,
    auto_window: u32,
    window: u32,
};

pub const StaticCheck = union(enum) {
    proceed,
    refused: model_registry.MemoryContextRefusal,
};
