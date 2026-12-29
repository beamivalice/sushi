# Hy4.1-Flash packed text prefill

Set `SUSHI_HY4_PACKED_PREFILL=1` before starting Sushi. This experimental switch is off by default.
Completed wide batches log `[hy4-packed] engaged` with batch, request, and token counts on batches
1, 10, 50, and every 100th batch thereafter.

The scheduler recruits queued requests without waiting for more arrivals. It considers short prompts and
short continuations of parked text conversations. The live-seat check is a read-only hint, bounded to
1,048,576 prompt tokens with an O(1) length fast-skip. Each request still has to pass normal admission
and prefix lookup. The generic `PackedGroup` checks actual widths after lookup, captures checkpoints
between the unsampled and sampled spans, and transfers each result once. Each forward fits the smallest
of the configured chunk, measured wide arena row count, and fixed input capacity.

Each layer takes one unpadded stream of embeddings, computes Engram hashes against independent histories,
then gathers the table rows together. The attention input mix runs across the stream. The existing
per-request front computes projections, RoPE, gated MLA, sparse indexing, sliding attention, and KV writes
at the request's own absolute offset. The FFN and its residual update run over concatenated fronts.
The final hidden state, DFly handover, and output buffers belong to each request. A batch of single-token
sampled tails can use the existing joined decode plan.

This path excludes media, M-RoPE, top logprobs, calibration, tensor parallelism, and offloaded experts.
Run `zig build test -Doptimize=ReleaseFast -Dmodel=hy4flash -Dtest-filter='hy4 packed prefill'`.
For the live comparison, build `sushi`, set `SUSHI_TEST_PACK_HY4FLASH` to a local Hy4.1-Flash pack,
then run `python3 tests/hy4flash/test_packed_prefill.py`.

## Optional hybrid GPU + ANE Engram prefill

Single-device served Hy4.1-Flash loads can opt into an external Core ML adapter via `SUSHI_HY4_ANE_DIR`.
Use only a trusted directory prepared for the exact model pack. The loader opens `libhyane.dylib` from
that directory and passes copied row IDs and raw Engram rows to the adapter.

When a wide prefill unit runs alongside active decode (`setSidePass(xfm, true)`), Engram value and key
projections are offered to the adapter (including bank 0 on cross-chunk lookahead; without lookahead,
bank 0 stays on Metal). Consumed FP16 outputs feed direct FP16 Metal kernels (`sushi_hy4_engram_value_f16`
and `sushi_hy4_engram_key_rms_f16`), with per-tensor `eval` above 800 rows to stay well inside the wide
host ring. Standalone prefill and decode remain strictly on Metal and return to GPU automatically as soon
as the concurrent decode ends.
