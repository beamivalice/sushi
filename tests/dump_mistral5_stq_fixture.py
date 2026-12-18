#!/usr/bin/env python3
"""Writes MISTRAL5_STQ_SRC_TINY: the MISTRAL5_TINY consolidated checkpoint with its routed and shared experts
widened to the STQ grid (expert latent and hidden width 128), so `bento pack-mistral5 --experts stq` can round them.

Every non-expert tensor is copied byte for byte. The widened tensors are deterministic random values: MXFP4 experts
(e2m1 codes, UE8M0 scales), BF16 latent projections and norms, and BF16 shared-expert weights with power-of-two
F32 qscales. Without a source `tekken.json` a tiny Tekken v15 tokenizer of the model's vocabulary is written.

usage: dump_mistral5_stq_fixture.py <MISTRAL5_TINY dir> <out dir>
"""
import base64
import json
import os
import re
import struct
import sys

import numpy as np

WIDTH = 128
MOE = re.compile(r"^(layers\.\d+|mtp_layers\.0)\.(experts\.|routed_expert_|shared_experts\.)")


def read(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    header.pop("__metadata__", None)
    return header, data


def bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def main(src, out):
    params = json.load(open(os.path.join(src, "params.json")))
    dim = params["dim"]
    moe = params["moe"]
    moe["expert_latent_dim"] = WIDTH
    moe["expert_hidden_dim"] = WIDTH
    experts = moe["num_experts"]
    header, data = read(os.path.join(src, "consolidated.safetensors"))
    rng = np.random.default_rng(0x4D35_5354)
    tensors = []
    prefixes = []
    for name in sorted(header):
        m = MOE.match(name)
        if m:
            if m.group(1) not in prefixes:
                prefixes.append(m.group(1))
            continue
        lo, hi = header[name]["data_offsets"]
        tensors.append((name, header[name]["dtype"], header[name]["shape"], data[lo:hi]))
    for p in prefixes:
        for e in range(experts):
            for w, (rows, cols) in (("w1", (WIDTH, WIDTH)), ("w2", (WIDTH, WIDTH))):
                tensors.append((f"{p}.experts.{e}.{w}.weight", "U8", [rows, cols // 2], rng.integers(0, 256, rows * cols // 2, dtype=np.uint8).tobytes()))
                tensors.append((f"{p}.experts.{e}.{w}.weight_scale", "U8", [rows, cols // 32], rng.integers(119, 123, rows * cols // 32, dtype=np.uint8).tobytes()))
        tensors.append((f"{p}.routed_expert_down_proj.weight", "BF16", [WIDTH, dim], bf16(rng.normal(0, dim**-0.5, WIDTH * dim))))
        tensors.append((f"{p}.routed_expert_norm.weight", "BF16", [WIDTH], bf16(1 + rng.normal(0, 0.05, WIDTH))))
        tensors.append((f"{p}.routed_expert_up_proj.weight", "BF16", [dim, WIDTH], bf16(rng.normal(0, WIDTH**-0.5, dim * WIDTH))))
        for w, (rows, cols) in (("w1", (WIDTH, dim)), ("w2", (dim, WIDTH))):
            tensors.append((f"{p}.shared_experts.{w}.weight", "BF16", [rows, cols], bf16(rng.normal(0, cols**-0.5, rows * cols))))
            tensors.append((f"{p}.shared_experts.{w}.qscale_weight", "F32", [rows, cols // 32], np.full(rows * cols // 32, 2.0**-6, dtype=np.float32).tobytes()))
    os.makedirs(out, exist_ok=True)
    meta, blob, at = {}, bytearray(), 0
    for name, dtype, shape, raw in sorted(tensors):
        meta[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}
        blob += raw
        at += len(raw)
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    with open(os.path.join(out, "consolidated.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + bytes(blob))
    index = {"metadata": {"total_size": len(blob)}, "weight_map": {name: "consolidated.safetensors" for name in meta}}
    json.dump(index, open(os.path.join(out, "consolidated.safetensors.index.json"), "w"))
    json.dump(params, open(os.path.join(out, "params.json"), "w"), indent=2)
    tekken = os.path.join(src, "tekken.json")
    with open(os.path.join(out, "tekken.json"), "wb") as f:
        f.write(open(tekken, "rb").read() if os.path.exists(tekken) else tiny_tekken(params["vocab_size"]))


# Tekken v15's published pre-tokenizer pattern; the loader refuses any other.
PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
           r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
           r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[CALL_ID]",
            "[THINK]", "[/THINK]", "<SPECIAL_17>"]


def tiny_tekken(vocab):
    """A Tekken v15 tokenizer of `vocab` ids: the specials above, the 256 bytes, then two-byte pieces. `kld` loads
    a tokenizer although the fixture's prompts are token ids."""
    pieces = [bytes([b]) for b in range(256)]
    pieces += [bytes([97 + i // 26, 97 + i % 26]) for i in range(vocab - len(SPECIALS) - 256)]
    return json.dumps({
        "config": {"version": "v15", "pattern": PATTERN, "default_vocab_size": vocab, "default_num_special_tokens": len(SPECIALS)},
        "special_tokens": [{"rank": r, "token_str": t, "is_control": not t.endswith("THINK]")} for r, t in enumerate(SPECIALS)],
        "vocab": [{"rank": r, "token_bytes": base64.b64encode(p).decode()} for r, p in enumerate(pieces)],
    }).encode()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
