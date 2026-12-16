# Bento PAIR1 Search Reductions & Tight WAVA Bounds (`bento-pair1-opt`)

Two standalone Lean 4.37.0 modules (**70 theorems**, `0 sorry`, `0` custom axioms, `0 native_decide`) auditing `PAIR1` `n=24..64` (`W=16` & `W=18`) exact algebraic reductions, certified pull pruning, WAVA horizon optimality limits, and golden-section scale probe cuts at `4523e88db`.

---

# Exact reductions for PAIR1 FP-WAVA · 4523e88db

**Prototype certified pull at n=40,44,48. Keep dense execution as the baseline at 24,28,32.** At 36, test both. A smaller candidate list alone is unsafe at every rate. A per-destination certificate can skip 75% of scores when it passes, with full enumeration on a miss. In a synthetic CPU test, whole-group skips saved 71–75% of score evaluations at W16 n=40–48 and only 1.2% at 24. These are work counts. GPU timing and DSv4.1 hit rates remain unknown.

Scope is the dense kernel's actual decisions, including the warmed initial row, half conversion, strict f32 minima, smallest-index ties, closure attempts and pinned fallback. This does not prove that FP-WAVA solves global tail-biting ML. All proposed production changes below target **zero additional NMSE** subject to the stated arithmetic and synchronization contracts. No GPU or Metal executable was run. The checkout was read only.

P = `src/encoder/pair_kernel.zig`, M = `src/encoder/metal_search.zig`. The requested `src/exl3/pair1_codebook.zig` is absent. The constants and decoder are in `src/exl3/expert_exl3.zig:22–51,372–381`. Objective modes are in `src/encoder/pair_search.zig:22–63`. The CLI defaults to blend (`cli.zig:115`), so raw-codebook measurements need validation with blend. The previous proof report targets c64dbc6b7b. Its W18 and warmup proposals are already present at M937–956,1646–1656 and P650–670,808.

## What fits

At phase j, k(j) = floor((j+1)n/8) − floor(jn/8) (`pair_search.zig:16–20`). Write C = 2^kc, A = 2^kn for current and next fresh bits, B = 2^(W−kc−kn). For each overlap b < B the graph is complete bipartite. Candidate a < A and fresh field u < C give

    cw = a·B·C + b·C + u     prev = a·B + b     dest = b·C + u

Thus A incoming and C outgoing, E = B·C destinations, A·E = 2^W scores per step. S = max E = 2^(W−floor(n/8)). The table shows maxima. Alternating rates use the shorter output row first.

| W | n | A by phase, first to second | S | S/32 per lane | max tiles, two half rows |
|---|---|---|---:|---:|---:|
|16|24|8|8192|256|1|
|16|28|16,8|8192|256|1|
|16|32|16|4096|128|2|
|16|36|32,16|4096|128|2|
|16|40|32|2048|64|4|
|16|44|64,32|2048|64|4|
|16|48|64|1024|32|8|
|18|44|64,32|8192|256|1|
|18|48|64|4096|128|2|

* **Existing W16 pull layout needs n ≥ 56** and dispatches 56–62. It has 512-state rows, kn=7/8 tables and a 16-bit word. 64 uses separate scatter (P1188–1206,1363–1376,1443–1444,1683–1706,1730–1749). No admitted W18 rate fits 512.
* **Resized two-row pull** needs 4·tiles·S ≤ 32768 bytes (P38–69). W16 minima for 4/2/1 tiles are 40/32/24. W18 minima are 56/48/44 under the n≥44 admission rule. At equality keep metadata outside that allocation. One SG per tile can stream e=lane+32i using one active best at a time. S/32 is a loop count, not a required register count. One SG at 24 still executes 2048 dense scores per lane per step and loses inter-tile reuse. No performance threshold follows from feasibility.
* **Scatter K=2048** cannot even cover every destination when E>2048, including the long phases at W16 24–36 and both W18 rates. K≥E gives no coverage guarantee. A universal, predecessor-independent pull guarantee for arbitrary incoming metrics requires **all A**, even at high rates. An omitted a can have cost zero while every other predecessor costs D+1 for D its local distance. A pin can similarly isolate one predecessor. This is a one-step obstruction, not a claim about the distribution of reachable warmed rows.

## Ranked experiments

The percentages in the second column are **illustrative search-time sensitivities**, not benchmark results. For planning, multiply the stated affected time share by its fractional work saving and subtract incremental overhead in percentage points. The shares are explicit assumptions, not measurements. Do not add the rows.

| Priority and scope | Conditional search reduction | Change and exact work |
|---|---|---|
|1. Certified pull, 40–48, then 36 | ~30–33% at 40–48 if scoring takes 70% and added work costs 20 points | P1363–1445,1722–1751. Score A/4 first. Skip the rest only on a strict certificate. See CPU counts below. |
|2. Share decode across more tiles, W16 24–44 | ~7% if lookup takes 20% and staging costs 3 points | P28–34,262–315,399–415,694–699,771. Stage one row in place, double tile count, halve logical table words per tile. |
|3. Byte parents, all | ~5% if scratch stores take 14% and tracking costs 2 points | P643,746–751,804–834, M2419–2429. Cut main-pass device store bytes by 50.4–50.5% and remove traceback rescoring. |
|4. Share predecessor loads, W16 40–48 | ~3–4% if loads take 8% and shuffles cost 3 points | P263–266,288–295. Reduce lane-level loads by 75–87.5% at default geometry. Hardware broadcast could erase the benefit. |
|5. Remove dead final work | 0.78125% of fallback forward sweeps, weighted by fallback incidence | P942–985,999–1005. Stop after pi=126 and fence. Main pass still needs its final minimum. |

### 1. A certificate that includes the previous row

The centroid theorem in `proof/bento-pair1/PolarSphereViterbi.lean:494–515` compares local distances. For squared Euclidean ranking, let R² lower-bound every omitted centroid distance squared, δ² be target-to-centroid distance squared, and lo lower-bound previous costs in this block. In exact units, for positive a,b the following is sufficient by `sphere_lb`.

    a(a+b)·(best−lo) + b(a+b)·δ² < ab·R²

Try a=b=1 first. This form needs no square root. For GPU equivalence prefer the following box test, which avoids assuming real SSE equals nested rounded FMAs.

1. Reuse the 24×24 cell lookup, with a new per-(cell,kn,e) list sorted by **maximum absolute coordinate difference** from the centroid. Store M=A/4 candidate bytes and a conservative lower bound R on the first omitted distance in that norm. Use the actual objective weights. For one kn the list alone costs 576·2^W/4 bytes, 9 MiB at W16 and 36 MiB at W18. A mixed rate needs both lists. The current squared-distance ranks do not supply this R directly.
2. Reduce lo = min over a of prev[a·B+b] once per overlap, shared by C outputs. A tile minimum is safe but weaker. Let r = max(0,R−max(|tx−mx|,|ty−my|)). Every omission has at least one absolute residual ≥ r. For Metal, round R down, target offset up and r down through residual conversion, or use prevalidated bounds on the actual f32 residuals. Account for any flush-to-zero. Reject nonfinite/uncertain cases to dense. The guarantee uses the actual target, so the outer radial cell need not have bounded extent.
3. With F(p,x,y) = fma(y,y,fma(x,x,p)), stop only if **best < min(F(lo,r,0),F(lo,0,r))**. F must be monotone on nonnegative inputs. Use the original f32 comparison and lowest a on equal costs, including when continuing. Otherwise scan the complement, e.g. via a 64-bit membership mask. Preserve the exclusive INF cap. A whole-SG fast exit uses all lanes passing. Worst case is dense scoring plus overhead.
4. Keep dense recentering only at warmup, original half stores, endpoint tie and dead handling. Do not transplant the extra recenter at warm+64 (P1705,1816–1818), centroid-order tie rule (P1746) or scatter half-key selection (P1511). Identical winners give identical rows by induction and identical traceback. A failed certificate requires completing that row before continuing. Closure alone cannot certify it.

**Reproducible CPU probe.** Run `PATH="$HOME/.elan/bin:$PATH" lean --run Pair1Reduction.lean`. The optional main prints n, W, kn, passing destinations /2048 and passing groups /64. It uses the raw masked half decoder in 1/4096 units, exact integer SSE, one previous step from zero at (3072,−1024), four synthetic centers with offset (+384,−384), and 64 deterministic aligned groups of 32 per phase. Groups may repeat. These are neither learned polar centroids nor full warmed blend trajectories. For each phase, score saving = 0.75 × passing groups /64, averaged over phases. No cost is assigned to ranking, memory, computing lo or divergence within the completion path.

| W,n | kn ascending | passing groups in that order | score reduction |
|---|---|---|---:|
|16,24|3|1|1.2%|
|16,28|3,4|3,15|10.5%|
|16,32|4|27|31.6%|
|16,36|4,5|34,54|51.6%|
|16,40|5|61|71.5%|
|16,44|5,6|64,64|75%|
|16,48|6|64|75%|
|18,44|5,6|61,62|72.1%|
|18,48|6|64|75%|

### 2–5. Dense changes independent of polar quality

* **One row.** Finish all reads and keep each thread's best values private. Insert a TG barrier **before** overwriting the row and retain the existing barrier after stores. Reuse one snapshot per step, including mixed lengths. W16 defaults 1→2, 2→4, 4→8 tiles for 24/28, 32/36, 40/44 respectively. At 40/44 this meets 32 threads per tile with 256 threads. Adjust P48–69, metadata, terminal reduction and traceback aliasing. Each tile still has ≥768 scratch bytes. More accumulators and another barrier may cost more than saved loads. M1388–1392 selects full tables for blend even where P30–33 says zero. At W18 M1646 uses hash only. A separate 262144-word table would cost 1 MiB, require window-aware keys and P61,1173–1181, M1365–1382 changes. Validate every half2 against the device hash before assuming equivalence.
* **Parents.** Track strict f32 improvements in ascending a, store a byte (255 for no score below INF), then reconstruct cw = a·E+e. Record before half conversion, even if a live score rounds to INF. For long length S and short length s=S or S/2, row t starts at floor(t/2)(s+S)+(t mod 2)s. Store 64(s+S) bytes instead of allocating 258S, saving 50.39% or 62.79% capacity. Old actual writes were 2[64(s+S)+S] bytes. Retain half ping-pong or staged costs for the next step. Keep dense fallback scratch separately, e.g. M1845,2832–2836. A nibble alone lacks a dead marker at A=16.
* **Lane sharing.** G=E/threads, R=C/G where G divides C. Each aligned R-thread segment shares a predecessor per a. Load once and shuffle from the segment leader, or have each lane load a distinct a then shuffle across R. At W16 40,44,48 the uncapped R values are 4,8,8. For a cheaper pruning experiment at P294, skip a later a if prev ≥ best for every output and tile sharing that computation. Squared FMAs cannot decrease prev on finite inputs and the earlier index wins a tie. At 24 and 32 R=1, so P294 already does the reuse. For 28 and 36 R=2. Retune after thread caps.
* **Final step.** Fallback starts traceback from pin0, explicitly checks the pin at pi=0 and uses row126 at pi=127. Skip the last forward evaluation entirely, moving the device fence to after row126. Dense unpinned WAVA can only omit the final device write, e.g. keep = step≥warm && pi≠127. Reuse slot127 for row_init after changing P746,810 and host strides together.

## Audit findings and limits

* **Fallback write ordering risk at the requested rates.** P406–415 writes device half4 vectors by contiguous thread ownership. P943–964 rewrites the preceding device row with strided ownership. At n=24 and 1024 threads, vector 1 belongs first to tid 0 (G=8), then to tid 1. P980 fences only TG memory between these writes. The later device fence cannot retrospectively order the two producers. Avoid the first device write on pi=7,15,…,119 because recentering regenerates it from TG memory, or add a device fence before the rewrite. This is a static hazard, not a reproduced GPU failure.
* **Lowering the eligibility check alone is unsafe.** M1306–1317 uses a five-rate cache and unsigned n−56. Change the cache dimensions and key, table builder, lookup strides, scale dispatch (M1284–1297,3087 onward), group padding and fallback bindings together. M721,1712,1855 supplies a shared 16-byte dummy while P900,952 writes one uint per failed tile when S=8192. A fifth failure would exceed it on the proposed low-rate path. Allocate real per-launch storage there and on the deferred path M2845. W18 needs full-width cw for decoding and traceback, including P1764,1786. Dense P856 truncation is safe for packing because M4124–4126 takes only the low kc bits. P859 decodes the full word.
* **Existing n=64 scatter sentinel inconsistency.** P1510–1512 accepts a saturated half key below EMPTY. P1528 can then turn 65504 into 65472 on subtracting 32. Pull P1715 preserves INF. If saturated states should stay dead, guard decoded cost ≥ INF before subtraction. This is a concrete arithmetic discrepancy, with reachability under normal inputs unmeasured.
* **No free symmetry or fusion.** Raw W16 n=24 destination zero has eight distinct labels. In ticks the label (−598,3524) has neither sign flip, negation nor swap in that column. Word complement and high-bit XOR also fail at zero for all requested raw rows. This excludes those mappings, not every permutation or objective-specific coincidence. Equal labels at different predecessors do not license merging them. Two-step expansion with fan-ins A,C costs AC scores per final state versus overlapping staged minima. For constant width this is A/2 times the two-sweep count. For variable widths use exact total E·A·C versus 2·2^W with A the last fan-in, hence C/2. Preserve the intermediate half conversion and tie path even in a fused kernel.
* **Arithmetic limits.** Dropping target energy preserves exact integer ordering with a common scale and no overflow. It does not commute with half storage. In 1/4096 ticks, 4097 and 4098 both round to 4096, but adding one tick before conversion separates them. Suffix pruning requires a feasible incumbent and a lower bound for the same objective and endpoint. A global optimum bound does not preserve all WAVA survivors. No approximate NMSE claim is made.

## Lean check and complete inventory

`PATH="$HOME/.elan/bin:$PATH" lean Pair1Reduction.lean` passed silently on Lean 4.37.0, arm64-apple-darwin24.6.0. **35 theorems, zero warnings or errors**, no sorry, custom axioms or native_decide. Only Std is imported. The optional CPU experiment is separate from proof checking. These are mathematical models, not a verification of generated Metal, IEEE execution, or the memory model. In particular monotonicity, outward-rounded bounds, correct snapshots and equal replay scores are explicit implementation obligations.

| Count | Theorems | Scope |
|---:|---|---|
|4|step_range, geometry, phase_geometry, short_first|Schedule, capacities, degree identities|
|6|predecessor, destination, block_unique, no_parallel_edges, lane_share, staged_row|Block indexing, reuse, synchronized storage|
|5|unique_winner, certified_pull, ordered_skip, omitted_wins, scatter_hole|Tie-safe selection, lower bounds, omissions|
|5|sphere_lb, box_radius, strip_bound, box_pull, suffix_prune|Exact distance and monotone-score certificates|
|5|parent_roundtrip, trace_step, trace_congr, compact_rows, row_reads|Packed parents, deterministic replay, offsets|
|5|cancel_target, cancel_order, distribute_min, fused_stages, expanded_fusion|Integer objective and two-stage costs|
|5|half_tie, w18_payload, scatter_saturation, flip_fail, column_asymmetry|Rounding, packing and concrete decoder witnesses|

---

# PAIR1 WAVA bounds at sushi 4523e88db

**Keep the warm schedule as a quality heuristic.** No finite multiple of the graph diameter guarantees optimal tail biting. A common ancestor fixes the seam for the current traceback, but cannot finish an unread suffix. **Drop the last golden-section probe first.** It saves 10% of scale probe work without changing the returned midpoint.

## Exact horizons in pair steps

The input widths repeat every eight steps. With phase p, t steps shift
`B = floor((p+t)n/8) − floor(pn/8)` bits. The retained register is
`(s·2^B + packed_inputs) mod 2^W`. All targets are reachable iff B ≥ W. Below that, zero cannot reach 2^B. Phase zero minimizes B, so the all-phase diameter is **H = ceil(8W/n)**. The DP stores only W−k(p+t) low bits. Including the next width gives the exact **edge diameter E = H−1**. The same argument at a fixed seam uses B = ceil(tn/8) for a suffix ending at 128. Forgetting the initial bits for *identical inputs* says nothing about which inputs minimize cost.

| n | k[0..7] | W16 H / E | W16 warm | W18 H / E | W18 warm |
|---:|:---|---:|---:|---:|---:|
|24|3 × 8|6 / 5|24|6 / 5|—|
|28|(3,4) × 4|5 / 4|24|6 / 5|—|
|32|4 × 8|4 / 3|16|5 / 4|—|
|36|(4,5) × 4|4 / 3|16|4 / 3|—|
|40|5 × 8|4 / 3|16|4 / 3|—|
|44|(5,6) × 4|3 / 2|12|4 / 3|16|
|48|6 × 8|3 / 2|12|3 / 2|12|
|56|7 × 8|3 / 2|12|3 / 2|12|
|64|8 × 8|2 / 1|8|3 / 2|12|

Warm columns follow `metal_search.zig:934–960` when enabled. The W16 bucket at 28 exceeds 4H by four steps. Cutting to 20 would save 4/152 forward steps with no identity guarantee. W18 below 44 is mathematical only. W16 high rates can dispatch sphere kernels instead. The older proof report predates these dispatch changes.

## Why 1H, 2H, 3H and 4H all fail

**Lean, arbitrary nonnegative codeword costs, every table row.** Label an edge by its low two bits. Any label can be appended since k ≥ 3 and the retained width is ≥ 8. The branch metric reads both labels from the codeword. Tracks 1 and 2 cost zero when preserved on steps 0–126 and exchanged at 127. Track 0 preserved costs zero except one at 127. Everything else costs two. Starting flat, both zero tracks survive every nonempty suffix and any number of additional wraps. Every minimum open lap changes label. The zero-state loop costs one, while any cycle pinned on either winning track costs at least two. This also precludes universal root coalescence. In the module, `warm` counts ordinary suffix steps **before** the seam step, so use mH−1. The proof covers the shift graph independently of decoder realizability.

**Actual PAIR1 decoder, CPU counterexample.** For W16 n24, raw objective, use pair 0 equal to (−6842,−159)/4096 and pairs 1–127 all (3504,−1387)/4096. A cycle pinned at 6527 costs 372448881 in units of 2⁻²⁴ SSE. The following lower bounds minimize exact SSE over *every* cycle at the pin selected by dense half-row replay, including the first-root pin on fallback.

| Warm | Selected pin | Minimum SSE × 2²⁴ |
|---:|---:|---:|
|6 = H|4354|380160419|
|12 = 2H|838|374533729|
|18 = 3H|6487|373932372|
|24 = 4H|3655|376150485|

Thus even perfect pinned recovery loses here. Across all generator lengths 1–127, this tile excludes 118 lengths. Replacing the repeated numerator by (1427,−7529), (5899,3838), then (−4885,4746) excludes the remaining 6, 2 and 1 respectively. See `periodic.txt`. This excludes each fixed length separately. An adaptive oracle is outside this test.

**Unlimited exact additive wraps also fail.** On the first tile, from flat, full 8192-entry rows normalized by their minimum satisfy row 7 = row 5 ≠ row 6. Laps 6 and 7 both pick 2165 and trace 6487 → 6527 → 6487. Determinism repeats this two-lap pattern forever. The fallback pin 6487 loses to 6527. The CPU checks use integer costs, exact dyadic inputs and decoded values, and verify each pinned traceback and its sum. Lean proves the repeat implication. The numerical row comparisons and decoder replay are CPU evidence, outside the Lean proof. The production kernel itself runs a suffix and **one** 128-step sweep, then up to three traceback hops through the same rows (`pair_kernel.zig:645–874`).

## Exact stopping rules

* **Identity.** Let P map live states at cut t to their selected seam roots, Q map terminal states back to the cut, and R = P ∘ Q. If P is constant a, every continuation traces to a, including endpoint a. Finish the sweep and trace once from a. This equals the existing winner's first hop if it closes, otherwise its second hop, including the existing equal-edge prefix splice. A beam needs the same survivor set and ties, no later injection, and a live traceable endpoint a. This certifies only that beam's result. A dead path or missing pin needs the original recovery logic.
* **Global optimality.** In exact min-plus arithmetic let C(x,y) be the best lap cost and F(y) = minₓ [p(x)+C(x,y)]. For a closing selected trace at a, C(a,a) = F(a)−p(a). Every C(y,y) ≥ F(y)−p(y). Therefore stop if a minimizes the reduced score. A flat prior makes a closing overall winner sufficient. With p=(0,4) and C rows (2,3),(9,1), both endpoints select root 0, winner 0 closes, yet pin 1 costs only 1. A failed certificate is inconclusive. Rounded half rows, saturation and pruning can invalidate the additive bound. Use exact scores or certified bounds against the target objective for a global claim.
* **Warm starts.** Equality of complete normalized rows at the same phase with identical remaining inputs, arithmetic, masks and ties allows replay of the same future decisions. Include saved prefixes if replay crosses traceback history. A period-one repeat permits skipping further identical wraps. With exact additive costs a common offset preserves choices. Half rounding breaks that generalization. A shared winner, equal root mask or changed tile/scale supplies no such certificate.

## Kernel design and estimated savings

For dense `stepBodyEx`, initialize seam tags to edge IDs. Keep the winning predecessor per output in registers using the same pre-half FMA comparison and smallest predecessor branch on ties as traceback. Gather its tag once after the branch loop. For optional checks every two rows, reduce min/max over active tags per SIMD group, then combine across groups per tile at a uniform barrier. Once equal, freeze the tag. Do not return individual threads across a threadgroup barrier. With full tags at the end, follow R up to three times in registers, then trace only the closing endpoint or queue the original first root. Preserve the original dead/INF handling. This version needs no all-state check unless stopping tag propagation early.

A ushort suffices for the largest admitted edge ID (8191). Two tag banks add 4·sm bytes per tile beside the existing 4·sm cost bytes. At sm=8192 costs alone fill 32 KiB. Use device scratch or redesign the layout there. A single SIMD vote cannot cover the tile. Verify the forward scorer agrees with traceback, especially table/hash mixes, before using its tags.

CPU replay used the four repository `pair1_search_pin32.bin` inputs per rate, including one ×8 outlier, at both admitted widths. These Gaussian fixtures only approximate production workloads. For the 36 cases through n48 at actual defaults, 28 coalesced by step 128. Common-root shortcut saves **915/36 = 25.4 backward steps per tile** beyond the existing merge optimization, **zero forward steps**. Full tags reduce 6144 traceback steps to 4608 (all 36 closed). At 10% of baseline time in traceback, that projects to 1.026× overall before tag overhead. Overhead above 2.5% erases this gain. No GPU timing was taken.

The separate two-pass `sourceEx` only needs a pin from pass 0. Tag from the seam after the first 64 steps. On unanimity, stop the post-seam part immediately if the remaining baseline trace is guaranteed live, and run pass 1 pinned as usual. Guard against later overflow or invalid scores. With checks every two steps, 11/36 cases coalesced, saving 238/36 = 6.61 forward steps on average out of 256, before group synchronization and overhead. A final winner-tag lookup can also replace the 64-step pin traceback. Do not transfer this forward saving to FP-WAVA.

## Exact scale cut

`scaleScoreSource` computes an open score, re-centering at 64. Skipping its last 64 changes the score in general. Instead, in `metal_search.zig:3298–3354`, retain the final bracket update and break **before** the last `Probe.run` and score rotation. The return uses only (a+b)/2. For bracket [0.5,1.5] and tolerance 0.03, eight updates require only the initial two evaluations plus seven new ones. This cuts 10 → 9 evaluations, 9 → 8 probe batches, saving 128 pair steps per sampled tile for scale128, ideally 1.11× probe throughput. Keep any pending `Overlap.advance()` work scheduled separately for the internal overlapped caller. The proof covers returned values on successful execution, excluding timing, telemetry and errors from eliminated work.

## Verification and theorem inventory

Run from scratch with Lean 4.37.0. The first 18 lemmas adapt the checkout's `TrellisHorizon.lean`. The standalone module imports only Std.

```sh
PATH="$HOME/.elan/bin:$PATH" lean WavaTightBounds.lean
export TMPDIR="$PWD"
clang -O3 -ffp-contract=off probe.c -o probe
clang -O3 -ffp-contract=off periodic.c -o periodic
fixture=src/encoder/fixtures/pair1_search_pin32.bin
./probe "$fixture" > probe.csv
./probe "$fixture" pass0 > pass0.csv
./periodic > periodic.txt
```

CSV `coal=0` means no unanimity. `hop=4` indicates fallback with unscored placeholder zeros. `extra` counts backward steps beyond 128. Fixture runs use dense raw scoring, strict ascending ties, float FMA and half rows. The CPU checker also matches the stored W16 decoded fixture words.

| Group | Lean theorems in namespace Wava |
|---|---|
| Schedule | kstep_period8, bitsShifted_eq_closed, bitsShifted_phase0, bitsShifted_ge_phase0, bitsShifted_succ |
| Register | shiftLeft_or_eq_mul_add, stepReg_eq_arith, bitsShifted_cons, inputAccum_lt, runReg_eq, runReg_independent_of_s0 |
| Diameter | extractInputs_length, inputAccum_extractInputs, debruijn_reachable_of_ge, debruijn_unreachable_of_lt, edgeState_eq_runReg_narrow, horizon_full_iff, horizon_edge_iff, exact_reach, schedule_table |
| Counterexample | label_lift, cheap_body, follow_body, lap_law, optimal_cycle, both_survive, never_locks |
| Trace and optimality | coalescence, shortcut, splice, reduced_bound, flat_winner, closed_but_worse |
| Reuse | drop_final_probe, periodic_wrap |
