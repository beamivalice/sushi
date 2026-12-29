# Hy4.1-Flash packed text prefill

Set `SUSHI_HY4_PACKED_PREFILL=1` before starting Sushi. This experimental switch is off by default.
Completed wide batches log `[hy4-packed] engaged` with batch, request, and token counts on batches
1, 10, 50, and every 100th batch thereafter.

The scheduler recruits queued requests without waiting for more arrivals (`sched.packedPrefillTokens`).
It considers short prompts and short continuations of parked text conversations. The live-seat check is
a read-only hint bounded to 1,048,576 prompt tokens with O(1) prechecks and a 65,536-token per-call scan
budget under the queue lock. Each request still passes normal admission and prefix lookup. The generic
`PackedGroup` checks actual widths after lookup, captures checkpoints between the unsampled and sampled
spans, and transfers each result once. Each forward fits the smallest of the configured chunk, measured
wide arena row count, and fixed input capacity, running inside Hy4.1's single-band wide arena.

Each layer takes one unpadded stream of embeddings, computes Engram hashes against independent histories,
then gathers the table rows together. The attention input mix runs across the stream. Each request runs
attention (`layerAttnPacked`) at its own absolute offset for projections, RoPE, gated MLA, sparse
indexing, sliding attention, and KV writes, returning only its `[t, D]` attention output. The per-request
outputs concatenate into one `[T, D]` stream for a single whole-batch post-attention HC expand/mix/norm
and FFN. The final hidden state, DFly2.1 handover, and output buffers belong to each request. A batch of
single-token sampled tails uses the existing joined decode plan (`extendRows`).

This path excludes media, M-RoPE, top logprobs, calibration, tensor parallelism, and offloaded experts.
Run `zig build test -Doptimize=ReleaseFast -Dmodel=hy4flash -Dtest-filter='hy4 packed prefill'`.
For the live comparison, build `sushi`, set `SUSHI_TEST_PACK_HY4FLASH` to a local Hy4.1-Flash pack,
then run `python3 tests/hy4flash/test_packed_prefill.py` (or add `--restored` for long restored
multi-turn prefixes with DFly2.1).
