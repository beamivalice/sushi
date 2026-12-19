# Flash-Next: KLD of the served packs

Flash-Next (`qwen4_exp`) KLD tables, split out of [quality-kld](quality-kld.md). While STQ/EXL3 and BF16 serving loads
default to **Sushi Cooler** (`src/billing/static_bill.zig`), offline `sushi kld` loads uncapped (`LoadUse.offline`,
`loadTrunkCore` → `offline.afterLoad` in `src/kld.zig`, with no serving static ledger).

## Eight categories, 16×512 (current primary ranking)

The [8-category fixture](quality-kld.md#eight-category) at BF16 KV and `--qwen-gdn 32`, mean KLD to first EOS (7,283
positions: 1,024 each in code, math, reasoning, design, story; 937 stem; 641 wikitext; 585 multilingual) against the
BF16 teacher (dense KV, f32 GDN state and gate, MTP off; mean strict NLL `0.1934`). Two prompts per category — `all`
ranks packs.

| pack | code | math | reasoning | design | wikitext | multilingual | story | stem | all | top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sushi-2bpw | 0.0188 | 0.0218 | 0.0482 | 0.0545 | 0.2227 | 0.0909 | 0.1118 | 0.0350 | **0.0673** | 91.90% |
| Sushi-2.6bpw | 0.0090 | 0.0088 | 0.0255 | 0.0266 | 0.1445 | 0.0380 | 0.0471 | 0.0155 | **0.0342** | 94.63% |
| Sushi-STQ-2.75bpw 1.0 | 0.0059 | 0.0086 | 0.0239 | 0.0188 | 0.0987 | 0.0260 | 0.0576 | 0.0196 | **0.0295** | 94.73% |
| Sushi-STQ-2.75bpw 2.0 (6-bit STQ trunk) | 0.0050 | 0.0063 | 0.0198 | 0.0156 | 0.0948 | 0.0226 | 0.0438 | 0.0164 | **0.0250** | 94.73% |
| Sushi-4bpw | 0.0042 | 0.0030 | 0.0128 | 0.0116 | 0.0490 | 0.0137 | 0.0187 | 0.0074 | **0.0135** | 96.14% |

- **Takeaways**: raw wikitext is 3–4× harder than `all` on every pack (so prose-only wikitext tables measure packs at
  their hardest regime). Code (thinking off) and math (thinking on, low effort) are easiest; each step `2bpw → 2.6bpw → 4bpw`
  roughly halves `all`. Revision 2.0 of `Sushi-STQ-2.75bpw` (6-bit STQ trunk, peak GPU memory 48.5 GB while scoring)
  improves `all` from `0.0295` to `0.0250` at unchanged top-1 (`94.73%`). The [release gate](quality-kld.md#release-gate)
  scores on the `code8-prose8` fixture at `--kv-quant 8`.

## Legacy 16×512 wikitext raw teacher (`kv8`, first EOS, 7,186 positions)

Scored against the historical `mlx-serve-bf16-16x512-raw` teacher (bf16 GDN gate/state, `--tokens 512 --top-k 10
--ctx-size 8192 --no-mtp`). Sizes are GiB of GPU-loaded weight shards excluding the SSD n-gram table. Differences under
~1% sit inside the rounding-flip floor.

| pack | GiB | KLD (first EOS) | top-1 | notes |
|---|---:|---:|---:|---|
| Sushi-4bpw (2026-09-29, bf16 table) | 63.68 | **0.0592** | 92.89% | cosine loss 2.18%, all-pos 0.0554 (4-bit g32 table: 0.0654 / 92.72%) |
| oMLX oQ5e (GBP-DE) | 83.97 | 0.0625 | 92.40% | restacked; shipped 4/5-bit table |
| mlx-serve iQ-MLX 4.7bpw | 70.13 | 0.0676 | 92.26% | NLL 0.3963; shipped 4-bit g32 table |
| mlx-serve mixed-4-8bit (control, affine 4/8) | 70.13 | 0.0818 | 91.39% | cosine loss 2.63%, all-pos 0.0752 |
| Sushi-3bpw (2026-09-29, 4-bit g32 table) | 49.33 | 0.1036 | 90.31% | bf16 table: 0.1006 / 90.80% |
| Sushi-2.6bpw (4-bit g32 table) | 43.95 | 0.1355 | 89.08% | bf16 table: 0.1303 / 89.33% (pipelined GDN prefill drift: 0.1371 / 89.23%, +1.17%) |
| oMLX oQ4e (Jundot) | 69.21 | 0.1370 | 88.87% | restacked (`weight_scale` folded) |
| affine q3 (routed 3-bit g64, dense 8-bit) | 54.94 | 0.1444 | 88.05% | bf16 table |
| mlx-serve iQ-MLX 3.3bpw | 50.60 | 0.1987 | 86.28% | imatrix-weighted affine |
| Vontra 4-bit g32 (TensorFold) | 75.60 | 0.2074 | 85.01% | as published |
| Sushi-2bpw (4-bit g32 table, `--kv-quant off`) | 34.97 | 0.2080 | 85.94% | BF16 KV (unlike kv8 rows above); NLL 0.5390 |

<a id="kv-width"></a>
### KV cache width (`kv8` vs `kv6` vs `kv4`)

Same-binary A/B deltas (`--tokens 512 --top-k 10 --ctx-size 8192 --no-mtp`):

| pack / teacher | `--kv-quant 8` (default) | `--kv-quant 6` | `--kv-quant 4` | delta vs kv8 |
|---|---|---|---|---|
| Sushi-3bpw (raw teacher, 7,186 pos) | 0.1047 / 90.34% | — | 0.1142 / 89.65% | kv4: **+9.05% KLD**, -0.70 pp |
| Sushi-2.6bpw (raw teacher, 7,186 pos) | 0.1355 / 89.08% | — | 0.1458 / 88.84% | kv4: **+7.63% KLD**, -0.24 pp |
| Sushi-2.6bpw (`gdnf32-v1`, 7,539 pos) | 0.1143 / 90.79% | 0.1156 / 91.07% | 0.1239 / 90.53% | kv6: **+1.19%** (~floor, 77% bytes); kv4: **+8.44%** |

`kv4` costs ~8–9% KLD (well above the 1% rounding-flip floor) and is worth taking only when KV memory is tight. `kv6`
saves 23% of KV bytes (6.5 vs 8.5 bits/element) at ~1% KLD (near the noise floor).

<a id="gdn-f32-teacher"></a>
## The f32 GDN teacher (gate and state)

The legacy teacher above rounded the GatedDeltaNet gate and state to BF16 and could not price GDN precision. Teacher
`qwen38-flash-next-bf16-gdnf32-v1` captures the BF16 checkpoint with `--kv-quant off`, f32 GDN gate and state
(`--qwen-gdn 32`, now the default), `--no-template`, `--ctx-size 20480`, `--top-k 10`, `--no-mtp`, `MLX_ENABLE_TF32=0`.
Its raw NLL is `0.2584` vs `0.2972` for the old teacher, so raw numbers are not comparable across teachers.

Arms on **Sushi-2.6bpw** (`kv8`, `--no-mtp`):
- **a** (removed): bf16 gate, bf16 state
- **b** (`--qwen-gdn 16`): f32 gate, bf16 state
- **c** (`--qwen-gdn 32`, default): f32 gate, f32 state

### Raw 16×512, first EOS (7,539 positions)

| arm | KLD | top-1 | NLL | paired KLD diff (95% 128-row block-bootstrap CI) |
|---|---:|---:|---:|---|
| a (bf16 gate/state) | 0.117092 | 91.06% | 0.380222 | — |
| b (`--qwen-gdn 16`) | 0.114813 | 91.01% | 0.378234 | `b - a`: **-0.002279** `[-0.004711, -0.000048]` (-1.95%) |
| c (`--qwen-gdn 32`) | 0.114252 | 90.79% | 0.376931 | `c - b`: -0.000561 `[-0.002512, +0.001482]` (-0.49%); `c - a`: **-0.002840** (-2.43%) |

### Long context (held-out Zig `code2`, 256 forced rows per depth, 0 13-gram overlap with tuning corpus)

| `code2` depth | teacher NLL | a | b (`--qwen-gdn 16`) | c (`--qwen-gdn 32`) | `a - b` (95% CI) | `c - b` (95% CI) |
|---|---:|---:|---:|---:|---|---|
| 2048 | 0.154 | 0.026049 | 0.025315 | 0.026826 | +0.000734 `[-0.0051, +0.0074]` | +0.001511 `[-0.0010, +0.0044]` |
| 8192 | 0.875 | 0.079187 | 0.064072 | 0.063399 | **+0.015115** `[+0.0008, +0.0333]` | -0.000674 `[-0.0084, +0.0074]` |
| 16384 | 0.525 | 0.071620 | 0.057347 | 0.054681 | +0.014273 `[-0.0058, +0.0421]` | -0.002666 `[-0.0100, +0.0041]` |
| all 768 rows | — | 0.058952 | 0.048912 | 0.048302 | **-17% KLD** (`a → b`) | -1.2% (`b → c`, noise) |

- **Takeaways**: the f32 decay gate is a real KLD win (~2% raw, ~17% on unseen long-context code) at zero runtime cost;
  f32 recurrent state (`--qwen-gdn 32`) adds ~0.5–1% further KLD improvement (within noise) at +54 MB per persisted
  checkpoint, which `--qwen-gdn 16` reclaims on smaller machines ([qwen4-perf](qwen4-perf.md#gdn-f32-cost)).
- **Long-context eval pitfalls**: single-text autocorrelated chat histories show mixed signs across depth bins,
  single-forward prefill fixtures skip chunk-boundary state rounding, and memorized texts (e.g. `serde_json` `de.rs`,
  teacher NLL ~0.001–0.058) have no KLD to resolve — keep long-context KLD texts only where teacher NLL > ~0.1.
