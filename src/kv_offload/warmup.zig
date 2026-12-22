//! Prefill tail warm-up: after a long prefill the last pages of each offloaded layer are the ones decode reads next,
//! so they are promoted to the LRU head (and kept resident) instead of being left to eviction by the prefill
//! chunks that followed them. The budget is capped at 15% of the pool divided by the active requests, so a
//! prefilling request can never push a decoding peer's pages out at `c > 1`.
//! MLX-free and arch-free.

const std = @import("std");
const types = @import("types.zig");
const pool_mod = @import("pool.zig");

pub const budget_percent = types.warmup_budget_percent;
pub const budgetSlabs = types.warmupBudgetSlabs;
pub const TailPlan = types.TailPlan;
pub const tailPlan = types.warmupTailPlan;
pub const Touch = types.WarmupTouch;

/// Spends one request's warm-up budget on resident pages. Never reads SSD: an absent page stays absent.
pub const Warmer = struct {
    pool: *pool_mod.Pool,
    budget: u32,
    touched: u32 = 0,

    pub fn init(pool: *pool_mod.Pool, active_reqs: u32) Warmer {
        return .{ .pool = pool, .budget = budgetSlabs(pool.n_slabs, active_reqs) };
    }

    /// A peer started or finished: recompute the cap (what was already touched stays counted).
    pub fn setActiveReqs(self: *Warmer, active_reqs: u32) void {
        self.budget = budgetSlabs(self.pool.n_slabs, active_reqs);
    }

    pub fn remaining(self: *const Warmer) u32 {
        return self.budget -| self.touched;
    }

    /// Promotes `key` to the LRU head if it is resident and budget remains.
    pub fn touch(self: *Warmer, key: types.PageKey) Touch {
        if (self.touched >= self.budget) return .capped;
        const id = self.pool.lookupPin(key) orelse return .absent;
        self.pool.unpinSlab(id);
        self.touched += 1;
        return .touched;
    }

    /// Warms `plan`'s tail of `layer` for request `(req_slot, req_gen)`, stopping at the cap. Returns pages touched.
    pub fn warmLayer(self: *Warmer, req_slot: u8, req_gen: u32, layer: u8, plan: TailPlan) u32 {
        var n: u32 = 0;
        var p: u32 = plan.first_page;
        const end = plan.first_page + plan.pages_per_layer;
        while (p < end) : (p += 1) {
            switch (self.touch(.{ .req_slot = req_slot, .layer = layer, .req_gen = req_gen, .page_id = p })) {
                .touched => n += 1,
                .absent => {},
                .capped => break,
            }
        }
        return n;
    }
};

const testing = std.testing;

test "warmup: budget is 15% of the pool split across active requests" {
    try testing.expectEqual(@as(u32, 150), budgetSlabs(1000, 1));
    try testing.expectEqual(@as(u32, 150), budgetSlabs(1000, 0));
    try testing.expectEqual(@as(u32, 75), budgetSlabs(1000, 2));
    try testing.expectEqual(@as(u32, 37), budgetSlabs(1000, 4));
    try testing.expectEqual(@as(u32, 0), budgetSlabs(6, 1));
    try testing.expectEqual(@as(u32, 0), budgetSlabs(1000, 1000));
    // Never above 15% of the pool in total, whatever the concurrency.
    for (1..40) |c| try testing.expect(@as(u64, budgetSlabs(4096, @intCast(c))) * c <= 4096 * 15 / 100);
}

test "warmup: tail plan clamps to the prefill length and spreads the budget over layers" {
    const a = tailPlan(1000, 4, 1000, 1); // budget 150 -> 37 per layer
    try testing.expectEqual(@as(u32, 37), a.pages_per_layer);
    try testing.expectEqual(@as(u32, 963), a.first_page);
    try testing.expect(a.total(4) <= 150);
    const b = tailPlan(10, 4, 1000, 1); // short prefill: the whole thing
    try testing.expectEqual(@as(u32, 10), b.pages_per_layer);
    try testing.expectEqual(@as(u32, 0), b.first_page);
    const z = tailPlan(100, 0, 1000, 1);
    try testing.expectEqual(@as(u32, 0), z.pages_per_layer);
    try testing.expectEqual(@as(u32, 100), z.first_page);
}

test "warmup: touching caps at the budget, reads nothing, and promotes tail pages past eviction" {
    var p = try pool_mod.Pool.init(testing.allocator, .{ .n_slabs = 40 }); // budget 6 for one request
    defer p.deinit();
    var w = Warmer.init(&p, 1);
    try testing.expectEqual(@as(u32, 6), w.budget);
    // 40 resident pages of layer 0, oldest = page 0.
    for (0..40) |i| {
        const a = try p.acquire(.{ .req_slot = 0, .layer = 0, .req_gen = 1, .page_id = @intCast(i) });
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    // Warm pages 0..9: only the first 6 are promoted, then the cap holds.
    const plan: TailPlan = .{ .first_page = 0, .pages_per_layer = 10 };
    try testing.expectEqual(@as(u32, 6), w.warmLayer(0, 1, 0, plan));
    try testing.expectEqual(Touch.capped, w.touch(.{ .req_slot = 0, .layer = 0, .req_gen = 1, .page_id = 7 }));
    try testing.expectEqual(@as(u32, 0), w.remaining());
    // Missing pages are never fetched.
    var w2 = Warmer.init(&p, 1);
    try testing.expectEqual(Touch.absent, w2.touch(.{ .req_slot = 9, .layer = 0, .req_gen = 1, .page_id = 0 }));
    try testing.expectEqual(@as(u32, 0), w2.touched);
    // The promoted pages 0..5 survive the next six evictions; pages 6..11 go instead.
    for (0..6) |i| {
        const a = try p.acquire(.{ .req_slot = 0, .layer = 0, .req_gen = 1, .page_id = @intCast(100 + i) });
        try testing.expectEqual(@as(u32, 6 + @as(u32, @intCast(i))), a.evicted.?.page_id);
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    for (0..6) |i| p.unpinSlab(p.lookupPin(.{ .req_slot = 0, .layer = 0, .req_gen = 1, .page_id = @intCast(i) }).?);
    // A peer finishing raises the cap.
    w.setActiveReqs(1);
    try testing.expectEqual(@as(u32, 6), w.budget);
    w.setActiveReqs(2);
    try testing.expectEqual(@as(u32, 3), w.budget);
    try testing.expectEqual(@as(u32, 0), w.remaining());
}
