#!/usr/bin/env python3
# sushi-test: tier=live boot=ram
"""Attach to resident G17 Flash MXFP4 TP2 with RAM caching only and no KV offload."""
import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
import sushi_test


def usage(text, mode=None):
    body = dict(model="sushi", messages=[dict(role="user", content=text)],
                max_tokens=64, temperature=0, reasoning_effort="low", stream=False)
    headers = {"Content-Type": "application/json"}
    if mode:
        headers["X-Sushi-Prefix-Cache"] = mode
    if os.environ.get("SUSHI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["SUSHI_API_KEY"]
    request = Request(sushi_test.url() + "/v1/chat/completions", json.dumps(body).encode(), headers)
    with urlopen(request, timeout=180) as response:
        result = json.load(response)["usage"]
    return result["prompt_tokens"], result["prompt_tokens_details"]["cached_tokens"]


def main():
    if os.environ.get("SUSHI_ARCH") not in ("mistral5", "mistral_large5"):
        sushi_test.skip("requires a resident G17 Flash TP2 RAM-only boot")
    nonce = sushi_test.attach()
    lines = [f"Item {i}: the blue vessel sailed east past the old lighthouse.\n" for i in range(10000, 11439)]
    prefix = nonce + "\n" + "".join(lines)
    prompt = prefix + "Which color is the vessel?"
    if usage(prompt, "read-only")[1] != 0:
        sys.exit("unexpected hit on a fresh read-only prompt")
    n, cold = usage(prompt)
    if cold != 0 or n < 4097:
        sys.exit(f"expected a long cold prompt, got {cold} of {n} reused")
    if usage(prompt, "read-only") != (n, n - 1):
        sys.exit("read-only missed the stored prompt")
    if usage(prompt, "bypass") != (n, 0):
        sys.exit("bypass reused a checkpoint")
    if usage(prompt) != (n, n - 1):
        sys.exit("missing exact prompt checkpoint")
    edited, hit = usage(prefix + "Which direction did the vessel travel?")
    if hit != n - 65 or hit >= edited:
        sys.exit(f"edited prompt restored {hit} tokens, expected {n - 65}")
    short = nonce + " short\n" + "".join(lines[:589])
    n, cold = usage(short + "Which color is the vessel?")
    _, hit = usage(short + "Which direction did the vessel travel?")
    if cold or hit != 8192:
        sys.exit(f"short final chunk reused {hit} of {n} tokens, expected 8192")


if __name__ == "__main__":
    main()
