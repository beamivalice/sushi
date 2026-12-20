# MiMo-V2.6-Flash: KLD of the served packs

> [!WARNING]
> **Unsupported from 1.5.1 / legacy MLX only (`cutoff in 2.0`):** `mimo_v2` has `guest = false` (`src/arch/registry.zig`), `packs.published = false`, no ongoing tests/benches/tuning, and runs on **legacy MLX** only (slated for cutoff in Sushi 2.0). KLD figures below are preserved historical records.

Split out of [quality-kld](quality-kld.md); shared KLD methodology stays there.

<a id="mimo"></a>
## MiMo (16x512, first EOS, student kv8)

Against the 2026-09-30 MOPD FP8-native teacher (`8,067` positions to first EOS; FP8-native vs BF16-rounded teacher differs by `0.0034` nats):

| Pack / Arm | KV Width | KLD | Top-1 | NLL | Binary / Notes |
|---|---|---:|---:|---:|---|
| `MiMo-V2.6-Flash-Sushi-2.3bpw` | **kv8 (default)** | **0.086035** | **91.95%** | 0.357721 | `83dc9b6c` (v1.1.0 gate) / `84d3ed8f` |
| `MiMo-V2.6-Flash-Sushi-2.3bpw` | kv6 | 0.088832 (+3.25%) | 91.62% | 0.362622 | `84d3ed8f` |
| `MiMo-V2.6-Flash-Sushi-2.3bpw` | kv4 | 0.113654 (+32.1%) | 90.42% | 0.397358 | `84d3ed8f` |
| FP8 NAX tile forced on prompt (`01319267`) | kv8 | 0.086674 (+0.74%) | 91.78% | 0.360444 | Stress arm (tile normally serves 9–128 rows only); within rounding-flip floor |
