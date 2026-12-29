#!/usr/bin/env python3
# sushi-test: tier=tool
"""Check ragged concurrent Hy4.1 prompts against uncached solo responses."""
import argparse
import concurrent.futures
import sys
import threading
import time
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
             "--prefill-chunk-min", "1024", "--prefill-chunk-max", "1024",
             "--prefix-cache-disk", "off"]
    flags += (["--mtp", "--prefix-cache-mem", "1GB"] if restored
              else ["--no-mtp"])
    with Server("hy4-packed", model=model, flags=flags, env=env) as server:
        server.wait_ready()
        status, models = request(server.base, "/v1/models")
        assert status == 200, models
        name = models["data"][0]["id"]
        labels = ("amber", "blue", "coral", "denim")

        def ask(messages, barrier=None):
            body = dict(model=name, temperature=0, reasoning_effort="off", max_tokens=8,
                        messages=messages)
            if barrier:
                barrier.wait(timeout=10)
            code, reply = request(server.base, "/v1/chat/completions", body)
            assert code == 200, reply
            message = reply["choices"][0]["message"]
            text = message.get("content") or message.get("reasoning_content")
            assert text, reply
            return text, reply["usage"]["prompt_tokens"]

        if not restored:
            prompts = [
                [dict(role="user", content=f"Label {word}. " + ("Sample text. " * reps) +
                      f"\nCopy this label verbatim with no explanation: {word}")]
                for word, reps in zip(labels, (34, 43, 52, 61))
            ]
            solo = [ask(m) for m in prompts]
            assert "[hy4-packed] engaged" not in server.log_text()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for order in (prompts, prompts[::-1]):
                    barrier = threading.Barrier(len(order))
                    batch = [pool.submit(ask, m, barrier) for m in order]
                    got = [future.result() for future in batch]
                    expected = solo if order is prompts else solo[::-1]
                    assert got == expected, (got, expected)
            log = server.log_text()
            assert "[hy4-packed] engaged" in log, "no joint forward"
            return

        # Restored mode: warm >2048-tok base conversations onto parked live seats, then send
        # distinct +64..128-token multi-turn continuations concurrently so packed wide prefill
        # engages over the uncached suffixes (not 1-token duplicate replays).
        bases = [
            [dict(role="user", content=f"Label {word}. " + ("Sample text. " * (reps + 720)) +
                  f"\nCopy this label verbatim with no explanation: {word}")]
            for word, reps in zip(labels, (34, 43, 52, 61))
        ]
        continuations = [
            f"Follow-up for {word}. " + ("Extra context. " * extra) +
            f"\nCopy this label verbatim with no explanation: {word}"
            for word, extra in zip(labels, (24, 30, 36, 42))
        ]

        def warm_bases():
            replies = [ask(base) for base in bases]
            return [
                base + [dict(role="assistant", content=reply), dict(role="user", content=cont)]
                for base, (reply, _), cont in zip(bases, replies, continuations)
            ]

        def clear_cache():
            for _ in range(40):
                code, reply = request(server.base, "/v1/prefix-cache/clear", dict(scope="model", model=name))
                if code != 409:
                    break
                time.sleep(0.05)
            assert code == 200, reply

        # Solo ground truth over restored live seats (must never engage packed prefill).
        turn2 = warm_bases()
        solo = [ask(m) for m in turn2]
        assert min(n for _, n in solo) > 2048, solo
        assert "[hy4-packed] engaged" not in server.log_text()

        # Concurrent packed restored batches (forward and reverse arrival orders).
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for reverse in (False, True):
                clear_cache()
                fresh_turn2 = warm_bases()
                order = fresh_turn2[::-1] if reverse else fresh_turn2
                expected = solo[::-1] if reverse else solo
                barrier = threading.Barrier(len(order))
                batch = [pool.submit(ask, m, barrier) for m in order]
                got = [future.result() for future in batch]
                assert got == expected, (got, expected)

        log = server.log_text()
        assert "[hy4-packed] engaged" in log, "no joint forward on restored continuations"
        assert "from the live state" in log, "no live-seat prefix reuse"


if __name__ == "__main__":
    main()
