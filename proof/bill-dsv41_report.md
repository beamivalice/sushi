# Track 4/8 (`lean-bill-dsv41`): Static Memory Bill, Admission/Borrow Ledger & DS4.1 Joined-Verify Formal Verification Report

**Target repository (read-only):** `sushi` (`origin/main` @ `0ad4d62e04ff8e1b432151b7330649f6c79271bc`)  
**Verifier:** `lean` — Lean `4.37.0` (`arm64-apple-darwin`, pure core Lean, zero Mathlib)  
**Status:** **47 public theorems** across 4 standalone `.lean` files — **0 errors, 0 warnings, 0 `sorry`, 0 `axiom`**.

| File | Public Theorems | Scope (`origin/main`) |
|---|---:|---|
| `PoolClass.lean` | 12 | `src/tensor/pool_class.zig`, `src/dsv41/dsv41_wide_bytes.zig:254-271` |
| `LedgerSoundness.lean` | 15 | `src/billing/ledger.zig`, `src/billing/static_bill.zig`, `src/billing/machine.zig:632-635`, `src/adaptive_serving.zig:311-331` |
| `BorrowSoundness.lean` | 10 | `src/dsv41/dsv41_borrow.zig`, `src/billing/policy.zig:1299-1378`, `src/dsv41/dsv41_bill.zig:290-305, 478-495` |
| `JoinedVerifyAndMonotonicity.lean` | 10 | `src/dsv41/dsv41_bill.zig:308-347, 535-607, 625-659`, `src/dsv41/dsv41_config.zig:271-278, 370-391`, `src/dsv41/dsv41_wide_bytes.zig:415-423` |

---

## 1. Concrete Counterexamples & Bugs Discovered (Machine-Checked)

### CE-1 (CRITICAL): `transfer_bytes` vs Static Ledger Double-Lending (+12 GiB Oversubscription) & `fetchSub` Wrap
- **Source locations:** `src/adaptive_serving.zig:311-331`, `src/billing/policy.zig:1355-1360`, `src/billing/machine.zig:632-635`, `src/billing/ledger.zig:550-553`, `src/billing/static_bill.zig:140-145, 572-614`.
- **Root cause:**
  1. `adaptive_serving.headroom` (`adaptive_serving.zig:315`) checks `bytes <= policy.headroomNow(lm.config.?, 0).live`, passing `reader = lm.config.?`. Inside `policy.headroomNow`, `promisedActive(active, lm.config.?)` calls `ledger.unseenBeside(lm.config.?.static_ledger)`, which **subtracts `lm`'s own `l.unseen`** (`ledger.zig:551-552`)!
  2. Consequently, `transfer_bytes` can reserve memory that is **already exclusively reserved** by `lm`'s static ledger (`l.room()`).
  3. Meanwhile, neither `static_bill.budgetFor` (`static_bill.zig:140-145`) nor `static_bill.admitProtecting` (`static_bill.zig:572-614`) reads `policy.transfer_bytes`.
- **Concrete witness (`LedgerSoundness.lean:transfer_static_ledger_double_lending_counterexample`):**
  - Single static-ledger model with `ceiling = 96 GiB`, `model_bill = seen = 80 GiB`, `ledger.budget = 96 GiB`, `l.unseen = 16 GiB`, `transfer_bytes = 0`.
  - Step 1: `adaptive_serving.reserve(12 GiB)` checks `12 GiB <= adaptiveHeadroomLive(96 GiB, 80 GiB, 0, 16 GiB, 16 GiB, 0) = 16 GiB` -> **SUCCEEDS** (`transfer_bytes := 12 GiB`).
  - Step 2: `static_bill.admit(16 GiB)` checks `decide(budget=96 GiB, committed=80 GiB, need=16 GiB)` -> **`.admit`** (`committed := 96 GiB`).
  - Result: `committed + transfer_bytes = 108 GiB > 96 GiB` (**+12 GiB oversubscription**, purely sequential, single model!).
- **Secondary bug (`transfer_relinquish_underflow_counterexample`):** `adaptive_serving.zig:330` uses raw wrapping `policy.transfer_bytes.fetchSub(bytes, .acq_rel)` without clamping (unlike `ledger.release`). A double-relinquish of `1024 B` wraps `0 - 1024` to `2^64 - 1024`, collapsing `headroomNow` and `admissionAvailableFor` to `0`.
- **Machine-checked fix (`LedgerSoundness.lean:repaired_transfer_ledger_safety`):**
  1. Pass `reader = null` (or deduct `l.unseenNow()`) in `adaptive_serving.headroom` so all ledgers' `unseen` reservations are respected.
  2. Include `policy.transfer_bytes.load(.acquire)` in `static_bill.budgetFor`'s `others` term (and clamp `relinquish` via CAS loop).
  - Proved inductively that `active + unseen_total + transfer_bytes <= ceiling` holds across transfer acquire, clamped relinquish, ledger allocation, and opening/sealing new models.

### CE-2 (HIGH): `hoist_bytes` Discontinuity Breaks Monotonicity in `seq` -> Real `ablationWorkspace` & `requestBillWith` Under-Reservation
- **Source locations:** `src/dsv41/dsv41_wide_bytes.zig:415-423`, `src/dsv41/dsv41_bill.zig:298, 314, 322, 339-341`.
- **Root cause:** `dsv41_wide_bytes.zig:417` bills the coalesced FP4 dequant table `nc * head_dim * 2` ONLY while `nc <= 131072` AND `L * min(index_topk, nc) >= 4 * nc`. The instant `seq` crosses `r * min(131072, L * index_topk / 4)`, `hoist_bytes` drops discontinuously to `0` (`JoinedVerifyAndMonotonicity.lean:hoistRawBytes_not_mono_seq`):
  - `L = 18, r = 2`: `2.25 MiB` at `seq = 4,608` -> `0 B` at `seq = 4,610`.
  - `L = 512, r = 2`: `64 MiB` at `seq = 131,072` -> `0 B` at `seq = 131,074`.
  - `L = 1024, r = 2`: `128 MiB` at `seq = 262,144` -> `0 B` at `seq = 262,146`.
- **Witness A — Joined-Verify `ablationWorkspace` Under-Reservation (`ablationWorkspace_hoist_cliff_counterexample`):**
  - Release DS4.1-Flash STQ config (`dim=5120, hd=512, topk=512, rate_groups=5`), `slots = 2`, `eff_block = 8` (`per_slot = 9`, `max_rows = 18`), `served_context = 4620` (`peer_end = 4637`), `prompt_len = 1`, `max_tokens = 64` (`end = 82`).
  - `ablationWorkspace` evaluates all `2..18` at `peer_end = 4637` (past the `4608` cliff -> `hoist = 0`).
  - An actual reachable joined-verify batch `rows = [9, 9]`, `seqs = [82, 4608]` (`82 <= end`, `4608 <= peer_end`) hits the `2.25 MiB` hoist cliff and **exceeds `ablationWorkspace` by `+1,403,456 B` (+1.34 MiB)**!
- **Witness B — Prefill `ablationWorkspace` & `requestBillWith` Under-Reservation:**
  - Release DS4.1-Flash STQ config, `chunk = 512`, `prompt_len = 132,096`, `max_tokens = 64`, `slots = 1`.
  - `ablationWorkspace` evaluates `forwardCapOnWith(c, true, 512, 132096, true) = 950,714,368 B` (`906.67 MiB`, past cliff -> `hoist = 0`).
  - Chunk #256 of the **same prompt** ends at `seq = 131,072`, where `forwardCapOnWith(c, true, 512, 131072, true) = 994,557,952 B` (`948.48 MiB`) — **under-reserved by `+43,843,584 B` (+41.81 MiB)**!
  - On non-ablated `requestBillWith`: `chunk = 512` under-bills chunk #256 by **`+6.73 MiB`** (`563.02` vs `556.28 MiB`), and `chunk = 256` (`prompt = 66,048` vs `seq = 65,536`) under-bills by **`+25.31 MiB`** plain (`431.81` vs `406.50 MiB`) / **`+27.00 MiB`** ablated!
- **Machine-checked fix (`repairedHoistRawBytes_mono_and_covers`):** For request-level upper bounds (`requestBillWith`, `ablationWorkspace`), replace `nc` in `hoist_bytes` with `nc_eff = min(nc, min(default_hoist_fp4_max_nc, L * index_topk / 4))`. Proved unconditionally monotone in `seq` and an upper bound over every earlier chunk `seq' <= seq`.

### CE-3 (MEDIUM): `forwardCap` Non-Monotonicity in `rows` Across `17 -> 18`
- **Source locations:** `src/dsv41/dsv41_config.zig:271-275`.
- **Witness (`JoinedVerifyAndMonotonicity.lean:forwardCap_not_mono_rows_17_18`):**
  - At `seq = 1,000,000`, `forwardCap(17, 1M) = 589,410,304 B` (`562.11 MiB`, linear scalar `192 * seq + 379 MiB`), whereas `forwardCap(18, 1M) = 288,800,768 B` (`275.42 MiB`, tiled wide sum + `256 MiB`) — a **-286.68 MiB drop**!
  - Request-level callers (`requestBillWith`, `ablationWorkspace`) safely mask this drop via `@max(prefill, forwardCap(verify_rows, decode_end))`, which our proofs confirm is necessary whenever `chunk >= 18`.

### CE-4 (LOW): `ledger.decide` Saturating-Add False Positive at `limit = u64.max`
- **Source locations:** `src/billing/ledger.zig:74, 182, 632`.
- **Witness (`LedgerSoundness.lean:decide64_u64Max_saturation_counterexample`):**
  - When `budget = u64.max` (the initial value of `Ledger.mut.limit` before `setBudget`), `committed = u64.max - 100`, `need = 200`: `decide` evaluates `(committed +| need) <= budget` = `u64.max <= u64.max` -> **`.admit`**, whereas `reserveMany` checks `need <= budget -| committed` (`200 <= 100`) -> **`OverBudget`**.
  - Proved (`decide64_sound_below_u64Max`) that for every realistic machine budget `budget < u64.max`, `decide = .admit <-> committed + need <= budget` is exact.

### CE-5 (STRUCTURAL): Joined-Verify `17`-Row Threshold, `dspark_block_size` (`5` vs `8` vs `15`), & Unbalanced vs Balanced Splits
- **Source locations:** `src/dsv41/dsv41_bill.zig:325-343, 642-659`, `src/dsv41/dsv41_config.zig:370-391`.
- **What we proved:**
  1. **Unbalanced splits DO exceed balanced splits in `spans` (`PoolClass.lean:joinedProjectionBytes_unbalanced_exceeds_balanced`):** Because `pool_class.poolBytes` is a non-concave quantized step function, on DS4.1 release (`dim = 5120`):
     - `total = 6, k = 2` (`eff_block = 5`): `[5, 1]` exceeds `[3, 3]` by **`+81,920 B` (+80 KiB)**.
     - `total = 16, k = 4` (`eff_block = 15`): `[13, 1, 1, 1]` exceeds `[4, 4, 4, 4]` by **`+147,456 B` (+144 KiB)**.
     - `total = 32, k = 4` (`eff_block = 15`): `[16, 14, 1, 1]` exceeds `[8, 8, 8, 8]` by **`+131,072 B` (+128 KiB)**.
     This formally justifies why `dsv41_bill.zig:340` cannot evaluate `spans` on the balanced split `widths[0..n]`.
  2. **Positive Split-Pattern Soundness Theorem (`JoinedVerifyAndMonotonicity.lean:ablation_loop_upper_bounds_all_splits_at_max_seq` & `threshold_17_sound`):**
     - For EVERY `eff_block <= 16` (`per_slot = eff_block + 1 <= 17 = verify_rows`, covering `dspark_block_size = 5, 8, 15, 16`), every individual slot width `w_i <= verify_rows` takes the scalar score branch (`192 * max(s_i, 1)`, independent of `w_i`), `k <= min(slots, total) = n`, and every `w_i <= min(total - 1, per_slot)`.
     - Therefore, **at fixed peak context `max(s) = max(end, peer_end)` (i.e., once CE-2's `hoist_bytes` cliff is fixed)**, the `2..max_rows` loop in `dsv41_bill.zig:332-342` **unconditionally upper-bounds ALL reachable balanced AND unbalanced split patterns `(w_1, ..., w_k)`**, INCLUDING at the `total = 17` wide-MoE cliff!
  3. **Reachability of the 17-row cliff (`dspark_block_reachability`):**
     - `dspark_block_size = 5` (`per_slot = 6`): NOT reached at `slots = 2` (`max_rows = 12`), reached at `slots >= 3` (`max_rows = 18`).
     - `dspark_block_size = 8` (`per_slot = 9`): reached at `slots >= 2` (`max_rows = 18`).
     - `dspark_block_size = 15` (`per_slot = 16`): reached at `slots >= 2` (hits full `row_cap = 32`).
  4. **Sharpness of `eff_block <= 16` (`eff_block_17_unbalanced_counterexample`):** If a future folded loop DSpark export ever allowed `eff_block = 17` (`per_slot = 18 > verify_rows`), unbalanced `[18, 1]` hits the wide branch inside `per_req` and **strictly exceeds** balanced `[10, 9]` in `joinedGroupsCapOn`. Recommendation: enforce `folded_dspark_block_size <= dsv41_config.max_block` (`16`) in `dsv41_flags.zig:161` / `dsv41_model.zig:2902`.

---

## 2. Complete Inventory of Machine-Checked Theorems (47 Total)

### `PoolClass.lean` (12 theorems)
1. `poolBytes_ge_self`: `∀ len, len ≤ poolBytes len` (zero under-allocation).
2. `poolBytes_small_exact_page`: exact 16 KiB page rounding up to `256 KiB`.
3. `poolBytes_upper_bound`: `∀ len, poolBytes len ≤ len + 16384 + (len + 15) / 16` (proves `dsv41_bill.zig:541, 547` never under-bills size-class rounding).
4. `classBytes_strict_mono`, `classBytes_mono`, `classOf_le_iff_le_classBytes`: exact Galois threshold of `classOf`.
5. `poolBytes_mono`: `a ≤ b → poolBytes a ≤ poolBytes b`.
6. `joinedProjectionBytes_mono`: monotonicity in `L`.
7. `joinedProjectionBytes_unbalanced_exceeds_balanced`: 3 concrete unbalanced > balanced witnesses on `dim = 5120`.
8. `joinedProjectionBytes_tight_linear_bound`, `sum_joinedProjectionBytes_linear_bound`, `spans_overcount_savings_32`: O(1) tight bound `n * 131072 + total * 86016` saving `37,617,664 B` (`35.875 MiB`) at `slots = 32, total = 32`.

### `LedgerSoundness.lean` (15 theorems)
1. `requestTerms_at_mono`, `contextFor_le_window`, `contextFor_sound`, `contextFor_galois`, `contextFor_mono_room`: exact Galois connection (`t.at r ≤ room ↔ r ≤ contextFor room t window`) for `ledger.zig:595-617`.
2. `reserveStep_preserves_inv_and_no_overflow`, `reserveMany_preserves_inv`: atomic line-sum conservation, budget safety, and zero `u64` overflow.
3. `releaseLine_preserves_inv_no_underflow`: clamped release prevents underflow and preserves exact line-sum conservation.
4. `requestEnded_preserves_inv`: under no-over-park (`held ≤ r_state + was`), `replaceLine` preserves `committed ≤ budget`.
5. `cede_preserves_inv_and_served_context`: proves `cede` preserves `inv`, `floor ≤ next_limit`, and guarantees `std.debug.assert(next_ctx >= served_context)` at `ledger.zig:398` **never panics**.
6. `decide64_sound_below_u64Max`, `decide64_u64Max_saturation_counterexample`: exactness below `u64.max` + saturation witness at `u64.max`.
7. `transfer_static_ledger_double_lending_counterexample`, `transfer_relinquish_underflow_counterexample`, `repaired_transfer_ledger_safety`: CE-1 witness, wrap witness, and inductive proof of the repaired system.

### `BorrowSoundness.lean` (10 theorems)
1. `forNeed_ge_iff_le_bound`: exact fixed point `h.forNeed need ≥ need ↔ need ≤ h.bound` (`policy.zig:1326-1333`).
2. `restore_guard_exact`: `h.forNeed work ≥ work + lent ↔ h.live ≥ (work - h.reusable) + lent` (`dsv41_borrow.zig:579`).
3. `union_pending_guard_exact`: `h.forNeed need + released ≥ need + unionPending ↔ h.live + released ≥ (need - h.reusable) + unionPending` (`dsv41_borrow.zig:445`).
4. `poolCap_simplified`, `poolCap_bounds_and_mono`: `poolCap = if rows ≤ 17 then min ramCap decodeCap else ramCap`, `≤ ramCap`, monotone in `(rows, decodeCap, ramCap)` (`dsv41_borrow.zig:41-44`).
5. `releaseCount_optimal`: exact minimum-prefix optimality and completeness (`dsv41_borrow.zig:399-406`).
6. `borrow_conserves_invariants_and_zero_double_lending`: `active + lentGlobal`, `lendableBytes`, `promisedActive`, and peer models' `headroomNow` are strictly invariant under borrow/restore — **zero cross-model double-lending**!
7. `admission_borrow_soundness`: `requestBillWith`'s net-lending admission inequality is borrow-invariant and implies full post-borrow safety `active_post + lentOther + unseenOther + transferBytes + stored + prefill ≤ ceiling`.
8. `cooler_admission_equals_headroom_bound`, `requestBill_cooler_margin_exact`: Cooler `admissionAvailableFor == Headroom.bound` and exact `BILL_MARGIN_BYTES` cancellation (`dsv41_bill.zig:298-300`).

### `JoinedVerifyAndMonotonicity.lean` (10 theorems)
1. `ablation_loop_upper_bounds_all_splits_at_max_seq`: main positive theorem over ALL reachable splits `(w_1, ..., w_k)` for `eff_block ≤ 16`.
2. `threshold_17_sound`: unconditional soundness of `joinedAblatedCap` at the `total = 17` wide-MoE boundary.
3. `dspark_block_reachability`: exact reachability table for `dspark_block_size ∈ {5, 8, 15}`.
4. `eff_block_17_unbalanced_counterexample`: sharpness witness at `eff_block = 17`.
5. `ablationLoopTerm_mono_slots_and_perSlot`: monotonicity in `(slots, eff_block)` for `eff_block ≤ 16`.
6. `forwardCap_not_mono_rows_17_18`: `-286.68 MiB` drop witness from `rows = 17` to `18`.
7. `hoistRawBytes_not_mono_seq`, `ablationWorkspace_hoist_cliff_counterexample`: CE-2 witnesses (`64/128/2.25 MiB` cliffs; `+1,403,456 B` joined-verify shortfall).
8. `repairedHoistRawBytes_mono_and_covers`: monotonic upper-bound repair.
9. `g17_margin_and_ram_cps_savings`: verified context/concurrency gains on 128 GB / 256 GB Macs.

---

## 3. Actionable Margin & Optimization Insights (128 GB / 256 GB Macs)

| # | Over-Conservative / Double-Counted Term | File:Line | Exact Savings (Release DS4.1) | Impact on 128 GB / 256 GB Macs |
|---|---|---|---|---|
| **1** | **Full-length `ram_cps = 4` checkpoint billing (`(1 + 4) * rate = 4,730 B/tok`)** assumes all 4 RAM checkpoints are at `100%` of `reach` instead of thinned `(0.25 + 0.50 + 0.75 + 1.00 = 2.5x)` (`3,311 B/tok`, or `2x` under eager write-through where `hotEntryCheckpointsKept = 2`) | `src/dsv41/dsv41_bill.zig:594-605` | **`1,419 B/tok` = `1.32 GiB` per 1M-token slot** (`g17_margin_and_ram_cps_savings`) | With `12 GiB` KV room (128 GB M5 Max): **2 -> 3 concurrent 1M slots (+50% concurrency)**; with `3 GiB` KV room: **681K -> 973K tokens (+42.9% context)**! On 256 GB M5 Ultra with `24 GiB` KV room: **5 -> 7 concurrent 1M slots**! |
| **2** | **`BILL_MARGIN_BYTES` (256 MiB) stacked inside `ablationWorkspace` & `forwardCap`** instead of `bills_machine.billMarginBytes()` (128 MiB on S6-measured G17s/G17d), AND stacked on top of static ledger's already-committed `ModelBill.margin` (128 MiB) | `src/dsv41/dsv41_bill.zig:308-344, 630-632`; `src/dsv41/dsv41_config.zig:273, 385, 472`; `src/billing/machine.zig:300` | **`256 MiB` per ablated static-ledger request** (`128 MiB` on off-ledger G17s/G17d) | Eliminates `384 MiB` stacked margin on a single ablated request (`+270K` tokens at `ram_cps=0` or `+54K` tokens at `ram_cps=4` per ablated slot). |
| **3** | **`persist_from` left at `0` in `dsv41_bill.ledgerTerms`** instead of `kv_disk_cache.MIN_PERSIST_TOKENS` (`4096`) | `src/dsv41/dsv41_bill.zig:601-606` (`ledger.zig:593`) | **`98.5 MiB` `points` + `disk_writer_permit_bytes`** per `<4K` request | High-concurrency short-prompt workloads (e.g. 16–32 concurrent tool-call/eval slots `<4K` tokens) save **1.5–3.1 GiB** of reserved headroom. |
| **4** | **`spans = n * joinedProjectionBytes(min(total - 1, per_slot))`** charges `n` slots each at `per_slot` (`32 * 16 = 512` rows when batch total is `32`) | `src/dsv41/dsv41_bill.zig:340` | **`35.875 MiB` per ablated request** at `slots = 32, total = 32, eff_block = 15` (`spans_overcount_savings_32`) | Replacing with proven O(1) bound `n * 131072 + total * 86016` (`6.625 MiB` vs `42.50 MiB`, within 2% of exact DP optimum `6.50 MiB`) reclaims `36 MiB`/slot. |
| **5** | **`eff_block` ignores `!config.drafterOn()`** in `ablationWorkspace` (falls back to `c.dspark.block = 5` -> `per_slot = 6` instead of `per_slot = 1`) | `src/dsv41/dsv41_bill.zig:325-329` | Avoids spurious `17`-row wide-MoE trigger at `slots = 3..16` when drafter is OFF | When drafter is disabled, `eff_block` should be `0` (`per_slot = 1`), keeping `max_rows = min(slots, row_cap)` and avoiding unnecessary wide-MoE + 6-row projection over-billing. |
| **6** | **`point_slots = 12` unconditionally billed in `ledgerTerms.points`** (`73.12 MiB` base, `+101 MiB` with `--loop` depth 3) even when prefix caching is disabled (`stride == 0`) | `src/dsv41/dsv41_bill.zig:589-596` | **`73.1 MiB`–`174 MiB` per concurrent slot** when prefix cache is off | Gating `ensureFixedOwners`'s `point_slots` allocation and billing on `stride > 0` reclaims **~1.2–2.8 GiB** across 16 concurrent slots on no-cache runs. |
