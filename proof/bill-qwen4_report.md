# Track 5/8 (`lean-bill-qwen4`): Lean 4 Formal Proofs, Counterexamples & Margin Insights

**Target commit:** `origin/main` @ `c64dbc6b7b` (read-only audit; `sushi` untouched)
**Verifier:** Lean 4.37.0 (`lean`), native `omega`, `bv_decide`, `decide` — **0 `sorry`, 0 `axiom`, 0 errors, 0 warnings** across all 4 proof files (**76 machine-checked theorems**).

| File | Scope (`origin/main`) | Theorems | Status |
|---|---|---:|---|
| [LoopSchedule.lean](./bill-qwen4/LoopSchedule.lean) | `src/loop_bundle.zig:17-44`, `src/qwen4/qwen4_loop.zig:299-479`, `src/qwen4/qwen4_forward.zig:95-135`, `src/qwen4/qwen4_bill.zig:57-86` | 16 | PASS (0 err, 0 warn) |
| [Qwen4Bill.lean](./bill-qwen4/Qwen4Bill.lean) | `src/qwen4/qwen4_bill.zig:98-216,524-652`, `src/billing/policy.zig:571-574`, `src/billing/ledger.zig:588-617`, `src/tensor/pool_class.zig:8-38`, `src/model.zig:974-1061` | 27 | PASS (0 err, 0 warn) |
| [KvOffloadSlab.lean](./bill-qwen4/KvOffloadSlab.lean) | `src/qwen4/qwen4_slab_layout.zig:56-152`, `src/kv_offload/types.zig:52-91,145-162,201-222`, `src/qwen4/qwen4_bill.zig:446-521` | 22 | PASS (0 err, 0 warn) |
| [Residency.lean](./bill-qwen4/Residency.lean) | `src/billing/residency.zig:10-644`, `src/billing/ledger.zig:331-360` | 11 | PASS (0 err, 0 warn) |

---

## 1. Key Theorems Proved

### A. Loop Visit-Schedule Bijection & Extra-Ring Bounds (`LoopSchedule.lean`)
- **`visitLayer_lt_layers`, `visitPass_lt_depth`, `visit_to_validCoord`, `visitOf_lt_visits`**: For any valid core `cs < ce ≤ layers` and `depth ≥ 1`, every visit `v ∈ [0, visits cs ce layers depth)` maps strictly inside `[0, layers) × [0, depth)` with `pass = 0` on prelude (`li < cs`) and coda (`ce ≤ li < layers`), and `pass ∈ [0, depth)` on core (`cs ≤ li < ce`).
- **`visitOf_visitPass_visitLayer`, `visitLayer_visitOf`, `visitPass_visitOf`**: Exact two-sided bijection between visit indices `Fin (visits cs ce layers depth)` and valid `(pass, layer)` schedule coordinates.
- **`extraRingSlot_lt_extraLayers`, `extraRingSlot_injective`, `extraRingSlot_surjective`**: Exact bijection between extra-pass visits `(pass ≥ 1, cs ≤ li < ce)` and extra KV/GDN ring slots `Fin (extraLayers cs ce depth)` — zero under-allocation and zero unused slots.
- **`passSlot_in_bounds`**: `qwen4_loop.zig:319-322` `passSlot` always stays `< num_passes - 1` for `num_passes ≥ 2` even when runtime `depth > num_passes`.
- **`extraLayers_and_visits_no_u64_overflow`**: Across full `u32` layer counts and `depth ≤ max_depth (8)`, `extraLayers < 2^35` and `visits < 2^36` (zero `u64`/`usize` overflow).
- **`countSpan_sum`, `loopExtraCounts_partition`, `qwen4_release_core_counts`**: `loopExtraLayerCounts` (`qwen4_bill.zig:57-86`) partitions `extraLayers` cleanly into `(attn, linear)` with `attn + linear = extraLayers` for any `isLinearLayer` predicate; verified on Qwen4 48L `[16, 32)` (`8 QSA + 24 GDN = 32`, `80` visits) and Qwen4-35B-A3B 40L `[12, 28)` (`8 QSA + 24 GDN = 32`, `72` visits).

### B. Qwen4 Hybrid Static Memory Bill & Pool-Class Envelope (`Qwen4Bill.lean`)
- **`kvBytesPerTokenAtBits_exact_g64`**: Whenever `64 ∣ head_dim` (holds on all release Qwen4 `D = 256`), `policy.zig:571-574` `dense * (2 * kv_bits + 1) / 32` equals the exact K+V codes + BF16 scales + BF16 biases byte count at group size 64 to the single byte (zero rounding error).
- **`qsa_history_exact_when_div`**: Whenever `ratio ∣ idx_hd` (release Qwen4: `idx_hd = 128, ratio = 4`), `qsaHistoryBytesPerToken` (`model.zig:1017`) and `extra_trunk_qsa` (`qwen4_bill.zig:117-118`) have zero rounding loss.
- **`poolAllocPages_le`, `poolBytes_single_bound`, `poolBytes_sum_sound`**: **Machine-checked proof of Sushi's pool-class billing envelope (`pool_class.zig:8-38`, `qwen4_bill.zig:167,200,591,639`).** For ANY `k` buffers with raw sizes `b₁, …, bₖ` summing to `R`:
  $$R \le \sum_{i=1}^k \mathrm{poolBytes}(b_i) \le R + \left\lceil \frac{R}{16} \right\rceil + k \cdot 16384$$
  proving the `1 + 1/16` pool-class slack + per-buffer page term in `ledgerTerms` never under-allocates.
- **`requestTerms_at_mono`, `contextFor_sound`, `contextFor_exact_max`**: `RequestTerms.at` (`billing/ledger.zig:595-599`) is monotonically non-decreasing in `reach`; `contextFor` (`billing/ledger.zig:606-617`) ALWAYS fits inside `room` and returns the **exact maximum** `r ≤ window` satisfying `t.at(r) ≤ room`.
- **`kv_floor_dominates_alignForward`, `qsa_floor_dominates_alignForward`**: Proves `kv_floor` (`256 * r`) and `qsa_floor` (`256 * qsa_layers * blk_row`) strictly dominate `KVCache.chunk_step = 256` alignment slack for all `reach`.
- **`qwen4_rate_monotone_in_loop`**: `ledgerTerms` per-token rate is monotonically non-decreasing in `(loop_extra.attn, unlimited_cp_rate)`.

### C. KV-Offload 16 KiB Slab Layout & Admission Deadlock Freedom (`KvOffloadSlab.lean`)
- **`packPhysBlk_roundtrip`, `packPhysBlk_no_sentinel_collision`, `logicalToPageSub_bijection`**: Bit-level `bv_decide` proof that `(slab_id << 4) | sub_blk` (`qwen4_slab_layout.zig:135-144`) round-trips losslessly for all `slab_id < 2^28`, `sub_blk < 16`, never aliases `invalid_block = -1` for `slab_id < 2^28 - 1`, and `logicalToPageSub` bijects `ℕ ↔ ℕ × Fin blocks_per_slab`.
- **`release_slab_layouts_valid`**: Verified over all 12 release Qwen4 combinations (`hkv ∈ {1, 2, 4}`, `D = 256`, `ratio = 4`, `bits ∈ {16, 8, 6, 4}`) that all 6 planes are 16-byte aligned, pairwise disjoint, contained in `[0, blk_bytes)`, and `used_bytes ≤ page_bytes`.
- **`activeTailSlabs_no_u64_overflow`**: `c * offloaded_layers * pinned_tail_slabs_per_layer < 2^56 < 2^64` across the entire Zig `(u32, u16, u8)` domain.
- **`requiredSlabs_deadlock_free`**: With `n_slabs ≥ requiredSlabs g c headroom` (`kv_offload/types.zig:72-75`), at least `headroom` unpinned slabs always remain available to the evictor (allocation cannot deadlock when `headroom ≥ 1`).
- **`autoSlabPoolBytes_sound_and_aligned`, `autoSlabPoolBytes_monotone_room`**: `autoSlabPoolBytes` (`kv_offload/types.zig:145-162`) always satisfies `≥ requiredSlabs * page_bytes`, is always a multiple of `page_bytes`, and is monotonically non-decreasing in `avail_room`.
- **`hostPlanAdmitted_exact`**: `HostPlan.compute` (`kv_offload/types.zig:205-219`) returns the exact largest `c ≤ requested_c` fitting `n_slabs` (for `requested_c < u32::MAX`).

### D. Multi-Model Residency & Two-Pass Donor Cede (`Residency.lean`)
- **`cedeSnapshot_invariants`**: From `billing/ledger.zig:331-360`, proves `cedable_now ≤ cedable_after_parked ≤ budget - floor`, `floor ≤ post_cede_limit ≤ budget` when `held_whole`, `base + postCedeUnseenFor base ≥ post_cede_limit`, and `max(budget, base + postCedeUnseenFor base) = max(budget, base)`.
- **`donorPosBefore_irrefl`, `donorPosBefore_asymm`, `donorPosBefore_trans`, `donorPosBefore_total`**: `DonorPos.before` (`residency.zig:406-425`) is a strict total order on distinct positions — guaranteeing deterministic `std.sort.pdq` and top-`k` compaction soundness.
- **`planDonorCede_sound`**: Two-pass `planDonorCede` (`residency.zig:495-579`) obeys exact conservation (`idle_given + parked_given + shortfall = want`), zero `u64` saturation (`≤ want`), idle-first priority (`idle_given = want → parked_given = 0`), and seal-floor preservation (`budget_after ≥ floor`) under `Ledger.cedeSnapshot` invariants.
- **`loads_alone_sound_when_positive_resident`**: When `totals = Totals.fromEntries entries` and every `.ready`/`.evicting` entry has `bytes_resident > 0`, `totals.resident_bytes - freed = 0` strictly guarantees `remaining_ready = 0` and `unseen = 0`.

---

## 2. Concrete Machine-Checked Counterexamples & Edge-Case Bugs Discovered

| # | Location (`origin/main`) | Lean Counterexample Theorem | Bug / Trap | Recommended Fix |
|---|---|---|---|---|
| 1 | `src/billing/residency.zig:244-256` (`pickLruVictimPos`) | `pickLruVictimPos_sentinel_bug_counterexample` | Initializes `best_used = i64::MAX`, `best_idx = usize::MAX` without checking `best_pos == null` (unlike `scanIdleEvictable:631`). An eligible unpinned `.ready` entry with `(last_used_ns = i64::MAX, index = usize::MAX)` is skipped (`returns null`). | Add `best_pos == null or ...` (mirroring `residency.zig:631`). |
| 2 | `src/billing/residency.zig:368-376` (`planLoad`) | `planLoad_loads_alone_zero_resident_counterexample` | `loads_alone` checks only `(totals.resident_bytes -\| freed) == 0 and other_reserved == 0`, omitting `unseen == 0` / `projected_count == 1`. A pinned `.ready` ledger entry with `bytes_resident = 0` and `post_cede_unseen = 40 GiB` lets an incoming `40 GiB` model bypass `static_ceiling = 64 GiB` (`total_projected = 80 GiB`, `projected_count = 2`). | Require `unseen == 0 and projected_count == 1` in `loads_alone`. |
| 3 | `src/kv_offload/types.zig:73` (`requiredSlabs`) | `requiredSlabs_u64_overflow_counterexample` | Non-saturating `@as(u64, c) * max_unique * max_pinned` (`u32 × u32 × u16 ≤ 2^80`) overflows `u64` at `(c = 2^31, max_unique = 2^31, max_pinned = 4)` (`= 2^64`). | Use saturating `*|`, `+|` in `requiredSlabs`. |
| 4 | `src/kv_offload/types.zig:160` (`autoSlabPoolBytes`) | `autoSlabPoolBytes_alignForward_u64_overflow_counterexample` | `wanted` uses saturating `*|`/`+|`, so it can saturate to `u64::MAX`; `std.mem.alignForward(u64, wanted, 64 MiB)` then computes `wanted + (64 MiB - 1)` with non-saturating `+`, panicking! | Clamp `wanted` to `u64::MAX - (granule - 1)` or use saturating `alignForward`. |
| 5 | `src/kv_offload/types.zig:85` & `src/qwen4/qwen4_bill.zig:516` (`spillBytesPerRequest`) | `spillBytesPerRequest_sat_undercount_counterexample` | `(ctx_tokens +\| (page_tokens - 1)) / page_tokens` saturates before dividing: at `ctx_tokens = u64::MAX, page_tokens = 8`, returns `2^61 - 1` instead of `2^61` (1-page undercount). Also omits `store.zig:32` 32-byte `.kvp` footer. | Use `(ctx_tokens - 1) / page_tokens + 1` (proven exact & overflow-free in `safe_divCeil_exact`). |
| 6 | `src/kv_offload/types.zig:205-212` (`HostPlan.compute`) | `hostPlan_u32_max_wrap_counterexample` | `while (c <= requested_c) : (c += 1)` overflows `c : u32` when `requested_c == maxInt(u32)` and `requiredSlabs(maxInt(u32)) <= n_slabs` (e.g. `offloaded_layers = 0` or `max_unique = 0`). | Guard `if (c == requested_c) break;` before `c += 1`, or iterate `c : u64`. |
| 7 | `src/billing/policy.zig:573` (`kvBytesPerTokenAtBits`) | `kvBytesPerTokenAtBits_u64_overflow_counterexample` | Non-saturating `dense * (2 * kv_bits + 1) / 32` wraps/panics when `dense ≥ 2^60, kv_bits = 8`, even though callers (`qwen4_bill.zig:108,589`) feed it saturating `*|`. | Use `(dense / 32) *| (2 * kv_bits + 1) +| ((dense % 32) * (2 * kv_bits + 1)) / 32` or `u128`. |
| 8 | `src/qwen4/qwen4_slab_layout.zig:78-81` (`SlabLayout.init`) | `slabLayout_bf16_alignUp_u32_overflow_counterexample` | Guard `plane <= maxInt(u32) / 2` allows `plane = 0x7FFFFFFF`, then `v_q = alignUp(plane, 16) = 0x80000000`, `v_q + plane = 0xFFFFFFFF`, and `alignUp(0xFFFFFFFF, 16)` overflows `u32` (and `pb <<= 1` at line 107 overflows if `blk_bytes > 2^31`). | Tighten guard to `plane <= (1 << 30) - plane_align` and bound quantized `qbytes`/`sbytes` similarly. |
| 9 | `src/model.zig:1017` + `src/qwen4/qwen4_bill.zig:117-118` (`extra_trunk_qsa`) | `qsa_history_truncation_counterexample` | Double floor division (`(n * 2 * idx_hd / ratio) / n * extra_attn`) is exact on release `idx_hd=128, ratio=4`, but under-bills by `> 5.33 B/tok` (`> 1.3 MiB` @ 256K) if a future model has `ratio ∤ 2 * idx_hd` (e.g. `n=10, idx_hd=128, ratio=6, extra_attn=8`). | Compute `divCeil(extra_attn * qsaPooledRowBytes, ratio)` directly instead of dividing by `base_attn_layers`. |

*(Also noted: `qwen4_forward.zig:126` computes `visit - (depth - 1) * cl` without guarding `depth ≤ 1` (`visitInfo_depth0_u64_wrap_counterexample`), safe today only because `loop_rt` is non-null iff `depth ≥ 2`; and `qwen4_bill.zig:522` doc comment says `ledgerTermsOffloaded` drops looped `extra_kv` checkpoint clones from RAM even though line 590 intentionally still bills dense `extra_trunk_kv * (1 + cp_kv_cap)`.)*

---

## 3. High-Impact Optimization & Memory-Margin Insights (64–128 GB Macs)

### Insight 1 (HUGE — **4.0 to 126 GiB** over-billed per request on Looped Qwen4): Triangular vs Rectangular Checkpoint Extra-KV Billing
- **Where:** `src/qwen4/qwen4_bill.zig:157-164` & `582-590` (`cp_kv_cap * extra_trunk_kv`).
- **Proven math (`triSum_closed_form`, `loop_checkpoint_triangular_overbill`, `qwen4_loop_checkpoint_overbill_gib`):**
  - Each `SSMCheckpoint` captured at `stride, 2·stride, …, M·stride` stores `[0..cp.pos)` rows of packed extra-pass K/V, NOT `[0..reach)`.
  - Actual total extra-KV tokens across all `M` stride checkpoints + 2 tail checkpoints at `reach = M · stride`:
    $$\sum_{j=1}^{M} j\cdot\text{stride} + 2\cdot\text{reach} = \frac{\text{stride}\cdot M(M+1)}{2} + 2\cdot\text{reach}$$
  - Current bill charges `(W / stride + 2) * reach` (rectangular, using full window `W` even on shorter prompts!).
  - **Exact raw over-bill on release Qwen4 48L/40L (`T = 3`, `loop_extra.attn = 8`, `stride = 4096`, `unlimited_cp = true`):**
    - **`64K` context (`M = 16`):** **3.98 GiB** (`kv8`, +6.25% pool slack = **4.23 GiB**) / **7.50 GiB** (`BF16`, +slack = **7.97 GiB**) over-billed per request!
    - **`256K` context (`M = 64`):** **66.94 GiB** (`kv8`, +slack = **71.1 GiB**) / **126.00 GiB** (`BF16`, +slack = **133.9 GiB**) over-billed per request — literally blocking 256K looped Qwen4 from fitting on a 128 GB Mac when `unlimited_cp` is active!
  - Even with bounded `K = cp_max` checkpoints (`bounded_checkpoints_tighter_bound`), subtracting the proven triangular slack `stride * K * (K - 1) / 2` tokens saves exact bytes at zero OOM risk.
- **Actionable fix:** For `unlimited_cp`, cap `cp_kv_cap` using the exact triangular ceiling `divCeil(M + 5, 2)` (cutting the billed checkpoint extra-KV term nearly in half for long contexts, or evaluating `reach`-dependent triangular billing at admission).

### Insight 2 (**136 MiB/seat → 544 MiB at `c = 4`**): `kv8` 16 KiB Slab Internal Fragmentation (`20.31%` Wasted Wired GPU RAM)
- **Where:** `src/qwen4/qwen4_slab_layout.zig:30-35,106-112` & `src/kv_offload/types.zig:134-162`.
- **Proven math (`slab_kv8_fragmentation_and_32k_gain`):**
  - On release Qwen4 (`hkv = 2, D = 256, ratio = 4`), `kv8` has `blk_bytes = 4,352 B`, so a `16 KiB` slab fits only `3` blocks = `13,056 B`, wasting **`3,328 B / 16,384 B = 20.31%`** of every wired slab and every SSD `.kvp` page! (`kv6` similarly wastes `18.75%`, whereas `kv4` wastes only `1.56%` and `BF16` wastes `0%`.)
  - On `auto_seat_cap_bytes = 1 GiB/seat`, `kv8` wastes **208 MiB/seat** (**832 MiB** across 4 seats) in unused slab padding.
  - Switching `kv8` to a **`32 KiB` slab** packs `7` blocks (`30,464 B`, `sub_blk ∈ 0..6 < 16`, still fits 4-bit `sub_blk` and NVMe-aligned!), slashing internal fragmentation from **20.31% → 7.03%** and reclaiming **136 MiB per 1 GiB seat** (**544 MiB at `c = 4`**) plus 13.3% fewer SSD `.kvp` bytes! (Bonus: `kv6` at `32 KiB` packs `9` blocks = `29,952 B`, cutting waste from `18.75% → 8.59%`!)

### Insight 3 (**Double-Counted `active_tail` + Retired `dense_staging` in `ledgerTermsOffloaded`**)
- **Where:** `src/qwen4/qwen4_bill.zig:616, 621-639` vs `src/billing/static_bill.zig:118` & `src/qwen4/qwen4_store.zig:238-247`.
- **Proven math (`offload_active_tail_double_count`):**
  - `active_tail` (`offloaded_layers * 3 * 16 KiB = 576 KiB/req`, `612 KiB/req` with `17/16` pool slack) is **strictly double-counted**: those slabs already live inside the pre-allocated `slab_pool` billed upfront in `ModelBill.kv_slab` (`autoSlabPoolBytes ≥ requiredSlabs * page_bytes`).
  - Furthermore, `dense_staging` (`dense_cap * (base_trunk_kv + head_kv) ≈ 61.3 MiB` at BF16 / `32.6 MiB` at `kv8`, `~65 MiB` / `~35 MiB` with pool slack + `kv_bufs`) is **retired** on dense→sparse transition (`cache.step > 2052` in `qwen4_store.zig:238-247`), yet remains permanently charged in `terms.fixed` for long-context seats (at `c = 4`–`8` seats: **260–520 MiB** at BF16 / **140–280 MiB** at `kv8` that could be credited via `max(dense_staging, sparse_growth)` instead of summing both!).
