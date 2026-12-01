#!/usr/bin/env python3
"""Splits `zig build test` across the PR CI legs (.github/workflows/pr.yml). A leg is a list of test binaries; every run
step of zig-out/test-plan.json whose binary a leg names runs in that leg, and every step whose binary no leg names runs
in the last one, so a new test binary is never left out of CI. Prints the leg's `-Dtest-step=<step>` arguments.

    scripts/ci_legs.py --plan zig-out/test-plan.json --leg <leg>
    scripts/ci_legs.py --list         # the legs, in matrix order
    scripts/ci_legs.py --binaries     # <leg>\t<binary> for every binary a leg names
"""
import argparse
import json
import os
import sys

# Balanced by each binary's ReleaseFast compile on a macos-26 runner (3 cores), the cost that dominates a leg, in
# minutes: test-server 10, test-deepseek 9, test-cooler 8, test-hy4 7, test-generate 6, test-cooler-requests 5,
# test-qwen 5, test-glm 5, test-mimo 5, test-kernels 5, test-host 4, test-encoder 4; the host leg also builds sushi (8).
LEGS = [
    ("host", ["test-host", "test-sushibar", "test-encoder"]),
    ("server", ["test-server", "test-generate", "test-kernels"]),
    ("cooler", ["test-cooler", "test-cooler-requests", "test-prefix-cache", "test-glm"]),
    ("archs", ["test-deepseek", "test-hy4"]),
    ("rest", []),
]


def binary_of(step):
    return os.path.basename(step["binary"])


def steps_for(plan, leg):
    names = [n for n, _ in LEGS]
    if leg not in names:
        sys.exit(f"ci_legs: no leg {leg!r}; the legs are {' '.join(names)}")
    named = {b: n for n, bins in LEGS for b in bins}
    present = {binary_of(s) for s in plan}
    missing = [b for b, n in named.items() if n == leg and b not in present]
    if missing:
        sys.exit(f"ci_legs: leg {leg} names {' '.join(missing)}, which the plan has no step for")
    last = names[-1]
    steps = [s["step"] for s in plan if named.get(binary_of(s), last) == leg]
    if not steps:
        sys.exit(f"ci_legs: leg {leg} has no step in the plan")
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan")
    ap.add_argument("--leg")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--binaries", action="store_true")
    args = ap.parse_args()
    if args.list:
        print(" ".join(n for n, _ in LEGS))
        return
    if args.binaries:
        print("\n".join(f"{n}\t{b}" for n, bins in LEGS for b in bins))
        return
    if not args.plan or not args.leg:
        ap.error("--plan and --leg go together")
    with open(args.plan) as f:
        plan = json.load(f)
    print(" ".join(f"-Dtest-step={s}" for s in steps_for(plan, args.leg)))


if __name__ == "__main__":
    main()
