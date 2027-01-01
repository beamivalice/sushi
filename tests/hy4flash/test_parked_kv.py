#!/usr/bin/env python3
# sushi-test: tier=tool
"""A large output allowance must leave short, reusable Hy4 prefixes small."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from sushi_boot import Server, pack, request


def main():
    flags = ["--max-concurrent", "2", "--ctx-size", "131072"]
    with Server("hy4-parked", model=pack("hy4flash"), flags=flags) as server:
        server.wait_ready()
        status, models = request(server.base, "/v1/models")
        assert status == 200, models
        model = models["data"][0]["id"]
        for word in ("blue", "green", "blue"):
            msg = {"role": "user", "content": (word + " ") * 1024 + "Repeat the color once. No other text."}
            status, reply = request(server.base, "/v1/chat/completions", dict(
                model=model, messages=[msg], max_tokens=120000, temperature=0, enable_thinking=False))
            assert status == 200, reply
        assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, reply["usage"]
        parked = [int(n) for n in re.findall(r"model parks (\d+) MB;", server.log_text())]
        assert len(parked) == 3 and 0 < max(parked) < 1024, parked


if __name__ == "__main__":
    main()
