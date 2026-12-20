# GLM-5.3: clamped EXL3 experts

GLM-5.3 clamped experts (`glm5_next`, `guest = false`, running on the **legacy MLX** backend slated for cutoff/migration in Sushi 2.0), split out of [engine-exl3-experts](engine-exl3-experts.md); shared EXL3 architecture stays there.

<a id="glm"></a>
## GLM clamped experts

GLM-5.3 routes `288` experts `top-8` (`hidden = 4096`, `expert_width = 2048`; shipped `Sushi-2.4bpw` is MCG W14, K2.25 `n36` on L3–36 and K2.5 `n40` on L37–44; all paths serve any window) through `moeClamped`: gate upper clamp and symmetric up clamp (`limit = 10`) apply in FP32 before SwiGLU across every admitted packed rate (`n16..n128` in eighth-bit steps). Bank geometry is checked before dispatch; router IDs stay on GPU. Every path below is bit-identical to the staged chain and always on for eligible shapes ([glm5-arch](glm5-arch.md)).

- **Distinct from MiMo's cooperative GEMV:** `INDEXED_COOP_SOURCE` accumulates lane partials `r = 0..15` outside simdgroup `g = 0..3` before F16 store; MiMo's XOR-shuffle/K-split epilogue rounds differently, so MiMo kernels are never GLM oracles. Gate and up share one dispatch (grid Z selects projection).
- **Decode lane kernels (rows 2–16):** keep slots in top-k order, prepare gate/up inputs in GEMV lane order (`half4` per lane; MCG/alpha/std1/spec1 any window; `-17%` at 1 row, `-29%` at 16), prepare middle in lane order, and run `downLaneCoop` (MCG/alpha/std1/spec1 any window, `pair1` w16, BF16 out; `-10–15%` vs fused middle/down).
- **One-row decode GEMV (`ONE_ROW_COOP_SOURCE`, `rows == 1`):** 2 output tiles/threadgroup × 2 k-tiles/iteration, preserving tile order and `r`-then-simdgroup epilogue (bit-exact to lane kernels; `n36`/`n40` chain `178.6 / 179.9 -> 140.5 / 144.8 µs/layer`). Requires input tiles `% 8 == 0` and output tiles `% 2 == 0`.
- **Multi-row weight sharing (`src/exl3/coop_rows2.zig`):** pairs (2..8 rows, 3-member reuse at 24 slots / 3 rows) equal-expert slots via ballot, decodes each weight once into independent FP32 accumulators, and reduces serially in `r`-then-simdgroup order (`coop_rows2.servesRate` covers every admitted `n`, MCG/std1/spec1 any window, `pair1` w16). Saved `-20%` on high-overlap layers and `+3.2–5.0%` end-to-end at `n40`.
- **Prefill (WIN32 + T2048 grid transpose):** prepares gate/up directly from token rows, builds inverse routing on GPU (`<= 512` experts), and skips WIN32's second 16-row MMA when run length `<= 16`. At full `T = 2048` chunks (`src/exl3/prefill_grid.zig`, every admitted `n`, MCG/std1/spec1 any window, `pair1` w16), physical X walks routing windows and Y walks 128-column output stripes (`-8.6%` L20 chain at `n36`; `+2.7–4.5%` prefill at `n40`). T2048 routed chain is GEMM-bound (~60% gate/up, ~30% down).
- **MCG/W12–W14 decode is pure ALU:** no codebook table or expanded weight plane to cache, and cross-round expert reuse at 8K is ~40%.

### Ruled out for GLM experts
- Alternate one-row GEMV shapes (4×2 `247.6 µs`, 2×4 `166.5 µs`, 4×4 spills `295.3 µs`, 1×4 `147.0 µs`, prefetch/1-tile epilogue neutral vs 2×2 `140.5 µs`).
- Window height 16 / single 16-row accumulator (`+7–19%`); 64/32-thread output groups (`<= 1.8%` or slower vs 128); `n36` SIMD word sharing (`+83–86%`).
- Verify rows through sorted prefill NAX (`+11–32%`, not exact); grid transpose below T2048 (`+1.24%` on 2037-tok gate); parallel 3-member reduction; group2 partner prepass (noise); split singleton/paired gate/up (`+1.61%`); grouped middle/down fusion (`+11.5%`); one-row fused middle/down (superseded by lane down).
- Lossy/numerics regressions: Route6 (code mean KL `0.334`), steady 4096-row chunks (code mean KL `0.034`), expert-pair cross-layer prefill (never cleared model gate, removed).
