#!/usr/bin/env python3
# sushi-test: tier=live boot=own pack=hy4flash boots=1
"""Check ragged concurrent Hy4.1 prompts against uncached solo responses."""
import argparse
import concurrent.futures
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sushi_boot import Server, pack, private_env, request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restored", action="store_true", help="exercise long restored prefixes and DFly2.1")
    restored = parser.parse_args().restored
    model = pack("hy4flash")
    env = private_env("hy4-packed")
    env["SUSHI_HY4_PACKED_PREFILL"] = "1"
    flags = ["--max-concurrent", "4", "--ctx-size", "8192", "--no-vision",
             "--memory-budget-gb", "100",
             "--prefill-chunk-min", "1024", "--prefill-chunk-max", "1024"]
    flags += (["--mtp", "--prefix-cache-mem", "1GB"] if restored
              else ["--no-mtp", "--prefix-cache-disk", "off"])
    with Server("hy4-packed", model=model, flags=flags, env=env) as server:
        server.wait_ready()
        status, models = request(server.base, "/v1/models")
        assert status == 200, models
        name = models["data"][0]["id"]
        prompts = [f"Label {word}. " + ("Sample text. " * (reps + (720 if restored else 0))) +
                   f"\nCopy this label verbatim with no explanation: {word}"
                   for word, reps in zip(("amber", "blue", "coral", "denim"), (34, 43, 52, 61))]

        def ask(prompt, barrier=None):
            body = dict(model=name, temperature=0, reasoning_effort="off", max_tokens=8,
                        messages=[dict(role="user", content=prompt)])
            if barrier:
                barrier.wait(timeout=10)
            code, reply = request(server.base, "/v1/chat/completions", body)
            assert code == 200, reply
            message = reply["choices"][0]["message"]
            text = message.get("content") or message.get("reasoning_content")
            assert text, reply
            return text, reply["usage"]["prompt_tokens"]

        solo = [ask(p) for p in prompts]
        assert "[hy4-packed] engaged" not in server.log_text()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for order in (prompts, prompts[::-1]):
                barrier = threading.Barrier(len(order))
                batch = [pool.submit(ask, p, barrier) for p in order]
                got = [future.result() for future in batch]
                expected = solo if order is prompts else solo[::-1]
                assert got == expected, (got, expected)
        log = server.log_text()
        assert "[hy4-packed] engaged" in log, "no joint forward"
        if restored:
            assert min(n for _, n in solo) > 2048
            assert "from the live state" in log, "no prefix reuse"


if __name__ == "__main__":
    main()
