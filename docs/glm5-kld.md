# GLM-5.3-Flash: KLD of the served packs

GLM-5.3-Flash KLD tables (`glm5_next`, `guest = false`, **legacy MLX** backend slated for cutoff/migration in Sushi 2.0), split out of [quality-kld](quality-kld.md).

## GLM-5.3-Flash: native BF16 teacher, 4x512 (2026-10-04)

GLM's release screen is `4×512` (`standard4`, native prompt lengths `242/261/190/183`, 2,048 rows, zero EOS; 2 code + 2 prose prompts reported separately) because a 16×512 BF16 teacher streams BF16 experts too slowly. Capture command: `MLX_ENABLE_TF32=0 sushi kld capture --prompts standard4 --tokens 512 --no-template --kv-quant off` (BF16 latent, FP32 KDA, dense chunk `<= 512`; current `glm5_kld_capture.zig` stamps `nax_arms` and `reference_numerics = !naxArms()` in `identity.json`). Students run resident with MTP and DFlash2 off.

### Against NAX-path teacher (`177c526f`, `enterTeacher()`, TF32 off, BF16 latent)

| Pack | Experts | Trunk | KLD | Top-1 | NLL | Code / Prose KLD | Peak active |
|---|---|---|---:|---:|---:|---:|---:|
| Sushi-2.3bpw | K2.25 L3–45, W14 | A6 g128 | 0.078609 | 89.94% | 0.4147 | 0.0460 / 0.1112 | 94.07 GB |
| **Sushi-2.4bpw (shipped)** | K2.25 L3–36+MTP, K2.5 L37–44, W14 | A6 g128 | **0.074213** | **90.33%** | 0.4160 | **0.0429 / 0.1055** | 95.88 GB |
| Sushi-2.5bpw | K2.5 L3–45, W14 | A6 g128 | 0.057151 | 91.06% | 0.3920 | 0.0316 / 0.0827 | 103.58 GB |

### Against earlier reference-arm teacher (not directly comparable to NAX-path table above)

| Pack | Trunk | KLD | Top-1 | NLL | Code / Prose KLD | Peak active | Commit / Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Sushi-2bpw (K2.0 W14) | A5 g128 | 0.103666 | 88.18% | 0.4406 | 0.0517 / 0.1556 | 83.53 GB | `69356b92`, `--kv-quant 16` |
| Sushi-2.3bpw (K2.25 W12) | A6 g128 | 0.092950 | 88.96% | 0.4323 | 0.0468 / 0.1391 | 94.08 GB | `3ed533d7`, TF32 on |
| A8 experiment (unshipped) | A8 g128 | 0.091519 | 88.87% | 0.4318 | 0.0441 / 0.1389 | 96.30 GB | same binary |
| Sushi-2.45bpw (K2.25 W12) | raw FP8 b128 | 0.091266 | 88.62% | 0.4304 | 0.0439 / 0.1386 | 102.51 GB | `56017748`, TF32 off |
| Sushi-2.5bpw (K2.5 W12) | A6 g128 | 0.072071 | 89.94% | 0.4075 | 0.0314 / 0.1127 | 103.59 GB | `00668fcb` |

K2.5 experts cut KLD ~22.5% vs K2.25 on the same A6 trunk; code KLD is ~3× lower than prose across all packs.

### KV Latent Width & Decode Attention Parity

- **`Sushi-2.4bpw` (`84d3ed8f`, 4×512, peak 95.91 GB at all three):** BF16 `0.073302` (`89.94%`, code `0.0350` / prose `0.1116`), **kv8 `0.074699`** (`89.89%`, `+1.9%`), **kv6 `0.073922`** (`89.79%`, `+0.8%`) — both within 1-ulp noise.
- **`Sushi-2.5bpw` kv8 (`694e36a3`):** 4×512 `0.071762` (`89.70%`) vs BF16 `0.072071` (`-0.43%`). Long context (59K & 66K prompts × 2048 vs own BF16 ref): **KLD `0.00715`**, top-1 **`96.8%`** to first EOS (496 positions).
- **FP32 composite B1/B3 decode attention vs fused NAX SDPA (`cc56be2b`, 2.5bpw kv8):** `0.071569` (`90.33%`) vs `0.071762` (`89.70%`, `-0.27%`); TF32 on: `0.071602` (`89.84%`).
