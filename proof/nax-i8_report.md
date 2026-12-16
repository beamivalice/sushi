# INT8 NAX verification at 59d2d65db

Read-only target `ref-sushi` at `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`. All source references below are relative to `src/`. Lean 4.37.0, core and Std only, CPU only.

**77 public theorems.** Each standalone file exited 0 with no Lean warnings or errors. The prohibited-token check returned no matches. The sandbox denied the priority change requested by `nice` and the escalation request failed. The wrapper printed `nice: setpriority: Operation not permitted` and continued to run Lean with two threads. Priority 10 could not be confirmed.

| Module | Public | Scope |
|---|---:|---|
| [FoldedFmaInt8.lean](nax-i8/FoldedFmaInt8.lean) | 28 | Finite binary16, fused rounding, PAIR1 scale certificates, FP8 LUT |
| [NaxInt32Bounds.lean](nax-i8/NaxInt32Bounds.lean) | 24 | Sharp prefix bounds, scale guards, affine correction |
| [NaxTileLayout.lean](nax-i8/NaxTileLayout.lean) | 25 | Grid inverses, lane origins, buffer separation, tails |

## Folded FMA and the scale contract

`encoder/pair_search.zig:36-58` bypasses scoring conversion in off mode. For active modes it casts the weight to half, fuses with bias 1536 and multiplies the signed low byte by the reciprocal scale. `encoder/pair_kernel.zig:123-136,2887-2935` contains the folded operation and its 21-rate test. `exl3/kernels_source_f16.zig:585-604` selects folded or unfolded weights and packs bytes 0 and 2 from each half pair.

The finite half decoder counts units of 2⁻²⁴. The exact product in integer-quantization coordinates is `p / 2^48 = 4096 h inv`. The two positive output binades have biased exponents 13 and 25, with spacings 2⁻¹² and 1. Both biases have significand 1536, even and divisible by 256. The proof rounds the exact biased sum once and derives the byte from the resulting 16 bits.

* `nearest`, `even_tie`, `odd_symmetry` and `sign_threshold` establish half-ULP error, parity, sign reversal and the closed zero interval [−0.5, 0.5]. Both signed zeros give zero.
* `no_clip_iff` gives the sharp open interval (−127.5, 127.5) for the unwrapped rounded integer. `scale_safe` and `pair1_no_wrap` derive this from the maximum magnitude and the inverse's rounding interval.
* `host_equivalence` assumes the exact relation w = 4096h. `scaled_representable` gives a half witness for positive folded magnitudes with significand below 2048 and shift at most 4, covering the observed range. `decoded_biases` proves the biased results differ by exactly 4096 as values. `sterbenz` and `subtraction_exact` construct an exact half for the difference for all 255 possible codes.
* The model specializes to finite operands and these normal output binades. It does not implement general exceptional IEEE operations or verify compiler lowering.

### Scale evidence

`exl3/expert_exl3.zig:22-52,370-378,423-431,462-474,586,605-658` rounds the masked half sum before multiplying by 4096, reduces both components, floors the maximum at 1e−6, then casts the binary64 quotient 127/M to half. The stored FP32 scale is the reciprocal of that rounded half.

A separate CPU scan read the table, deduplicated identical rows per window, enumerated codewords below 2^W, multiplied modulo 2³², rotated the second product left, masked each component and decoded its two halves with Python `struct` format `e`. It rounded their sum to half and took the maximum absolute value times 4096. W18 was included from n=44. All rates in the table are even.

| n | M | inv_sw_h_bits |
|---|---:|---|
| 24–26 | 2.734375 | 0x51ce |
| 28–32 | 2.728515625 | 0x51d1 |
| 34–40 | 3.533203125 | 0x507e |
| 42–54 | 3.53515625 | 0x507e |
| 56 | 3.5078125 | 0x5087 |
| 58 | 3.775390625 | 0x5034 |
| 60–64 | 3.71875 | 0x5045 |

Lean checks all seven pairs against strict half-step inequalities with slack greater than 2⁻²⁴ in M times the inverse. Here the half spacing is 1/32 and M ≤ 4, so the maximum overshoot is below 4/64. **The scan supplies the maxima.** Lean verifies the certificates and the bound for any weight covered by its maximum. The enumeration, Zig reduction and binary64 division implementation are outside that proof.

## Accumulator limits and scaling

`exl3/kernels_source_i8.zig:195-222,1031-1068` and `exl3/moe_i8_bn64.zig:81-145` restart int32 with a multiply, then issue three more 32-term multiply-accumulates. The inspected paths use GS=128. G1 below is a proposed single-scale full-row path.

| x range, w in [−127,127] | Max absolute term | GS=128 | Largest G1 K | Largest aligned K | First failing positive sum |
|---|---:|---:|---:|---:|---:|
| [−127,127] | 16,129 | 2,064,512 | 133,144 | 133,120 | 2,147,495,705 |
| [−128,127] | 16,256 | 2,080,768 | 132,104 | 132,096 | 2,147,498,880 |

`dot_bounds` covers every prefix. Constant activations at the minimum and weights −127 or +127 attain both endpoints. At K=133145 or 132105 respectively both signs overflow. GS=128 imposes no total K limit from the integer accumulator when each block restarts. Shape, allocation, index and floating-point limits still apply.

| K | Symmetric peak | Peak allowing −128 activations |
|---:|---:|---:|
| 640 | 10,322,560 | 10,403,840 |
| 2048 | 33,032,192 | 33,292,288 |
| 2560 | 41,290,240 | 41,615,360 |
| 5120 | 82,580,480 | 83,230,720 |
| 7168 | 115,612,672 | 116,523,008 |
| 18432 | 297,289,728 | 299,630,592 |

The first three are Qwen4 examples from `qwen4/arch.zig:896-909,1045`. The last three are the requested DSv4.1 widths. All are multiples of 128.

* **Tiny and zero groups.** `exl3/kernels_source_i8.zig:262-282,303-317,382-395` pre-scales BF16 when 0 < max bits < 0x0e00. The subnormal formula a·2⁻⁶⁹ and normal exponent increment 64 represent the same boost. Otherwise a positive finite maximum below 2⁻¹¹⁰ gets a 2⁶⁴ boost. In units of 2⁻¹⁴⁹, `boosted_range` proves the guarded reciprocal is at most 2¹¹⁷. Zero selects inverse zero. Nonfinite groups select a NaN scale. The conversion of nonfinite intermediates to integers is outside the finite proof.
* **Epilogue.** `exl3/kernels_source_i8.zig:87-101,115-125,917-931`, `exl3/kernels_source_f16.zig:657-659` and `exl3/moe_i8_bn64.zig:117-159` accumulate using xs per block and multiply by sw after the loop. Negative xs tags the boosted branch, which restores the magnitude and applies 2⁻⁶⁴. The proofs use exact common-denominator arithmetic. They do not establish FP32 reassociation or preservation of subnormal outputs under flush-to-zero.
* **Affine.** `affine_int8_nax.zig:47-50,252-294,739-784,863-880` uses groups of 64 or 128. Packed 4/5/6/8-bit codes are centered by 8/16/32/128. The 8-bit XOR allows −128 on the weight side. With symmetric activations the mixed bound applies by exchanging operands. Lean checks the byte transformation and the exact offset and bias correction using qsum.
* **FP8.** `fp8_int8_nax.zig:580-600,637-652,749-767,772-788` maps magnitude m to half bits m shifted left 7, representing E4M3/256. Lean checks all 79 finite fast-path maxima 0x30–0x7e against the compressed inverse LUT. The exact product magnitude is at most 127 + 1/16, itself representable in half, so nearest half rounding cannot push it to 127.5. Zero uses a zero inverse and 0x7f marks the effective scale NaN. The FP32 fallback for 1–47 is audited separately from the LUT proof.

## Grid and memory contracts

`exl3/moe_i8_bn64.zig:35-49,64-113,146-162` assigns SG g the 16×32 origin (16⌊g/2⌋, 32(g mod 2)). The inverse recovers g and local coordinates. The 32 lane origins are bijective over four horizontal vector positions and eight vertical positions per quadrant (`exl3/kernels_source_f16.zig:606-609`).

The requested 8×1 grid is a valid RPS=16 specialization of `exl3/kernels_source_i8.zig:964-1022`. The actual dense 128×32 body at lines 142–178, 222–259 uses **four** 32-row SGs. `dense128_refinement` identifies each half with logical SG 2g+pass, matching `exl3/kernels_source_f16.zig:675-678`. The separate fast presets at lines 1141–1146 of `kernels_source_i8.zig` use BN=128.

The BN64 array [2][4][2][4][2][32] covers 4096 uint words. Each writer has an inverse and each reader selects a valid producer. The smaller [2][4][4][2][32] array at `exl3/kernels_source_i8.zig:30,60-61,80-83,168,195-197,253-254` covers 2048 words. Both have disjoint alternating halves. The proof covers indices and parity, assuming valid launches, fitting address arithmetic and the kernel's barriers. It does not model concurrent memory ordering.

Rows clamp to the allocation's last row or the group's last row. Live stores stay in their expert run. The BN64 entry checks positive row count, K alignment and whole column tiles at `exl3/moe_i8_bn64.zig:346-355,399-402`. The window cap is 64 at `exl3/expert_exl3_kernels.zig:384`. Dense fast dispatch also checks column divisibility at lines 1702–1704. A partial M tile is safe under these premises. Arbitrary partial N tiles require additional guards.

## Concrete hazards and certified opportunities

No reachable overflow or wrap was found for the inspected valid PAIR1 shapes. The following counterexamples delimit the guarantees.

1. **Double rounding.** At n=56, cw=5689, the first masked word is 0x8040078a and its exact half sum is 0x074a (`exl3/expert_exl3.zig:41,370-378`). With inverse 0x5087 the host biased value is 1552.5000457763671875. Direct rounding gives 17. FP32 first gives 1552.5, then ties to 16. Keep the fused half operation at `encoder/pair_search.zig:47-49`.
2. **Flush-to-zero.** At n=24, cw=2, mask output 0x80c00402 sums to subnormal 0x0342. The folded byte is 9 with inverse 0x51ce and 0 if the folded input is flushed (`exl3/expert_exl3.zig:25,370-378`, `exl3/kernels_source_f16.zig:593-604`). This is a conditional hazard, with no device behavior inferred.
3. **Scale misuse.** Half h=0x27f8 and inverse 1 give +127.5, which rounds to +128 and packs as −128 at `exl3/kernels_source_f16.zig:585-604`. Also the 1e−6 floor alone at `exl3/expert_exl3.zig:643-657` would give 127,000,000 for an all-zero codebook, exceeding half's 65,504. Neither case meets the measured scale contract. For FP8, m=47 would require 127·256/0.46875 > 65,504. The fallback at `fp8_int8_nax.zig:780-785` prevents that overflow.
4. **Column tails.** If BN64 were launched with N=96 and a rounded-up grid, the second tile's odd SG would start at column 96 (`exl3/moe_i8_bn64.zig:149-159`). The host rejects this. For N=65 a start-only check at 64 would write through 67 (`exl3/kernels_source_i8.zig:928-931`). Four-column alignment suffices for that vector guard.
5. **G1 precision.** At `exl3/kernels_source_i8.zig:1055-1067`, every GS partial is exactly representable as FP32. A full row with 1042 terms of 127², one unit and zero padding totals 16,806,419, an odd integer above 2²⁴. It fits int32 but loses precision on FP32 conversion. Two partials +1 and −1 with scales 1 and 2 yield −1, while merging first gives zero.

**Optimization scope.** The low byte can replace explicit bias subtraction and rescaling under the certified scale and gradual-underflow premises. A single integer accumulator is range-safe for the listed widths if the design uses a shared row scale. Equal scales allow factoring in exact arithmetic. Different scales require separate treatment. The grid inverses permit regrouping logical row fragments without changing coverage. None of these results asserts a performance gain or bitwise FP32 equivalence for a changed reduction order.

## Recheck

```sh
for f in proof/nax-i8/*.lean; do
  nice -n 10 "$HOME/.elan/bin/lean" -j2 "$f" || exit 1
done
grep -nE '(^|[^[:alnum:]_])(sorry|axiom|native_decide)([^[:alnum:]_]|$)' proof/nax-i8/*.lean
```

The final grep should exit 1 with no output.
