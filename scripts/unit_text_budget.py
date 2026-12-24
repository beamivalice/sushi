#!/usr/bin/env python3
"""Audit Mach-O `.o` compile-unit `__text` sizes and `crypto.tls` isolation under `-Dunits`.

Parses `size -m <unit.o>` `__text` bytes and enforces `--max-mib` (default 1.35 MiB,
skipping `bento*.o` unless `--all` is passed), and verifies zero `crypto.tls` symbols
outside `host_net_tls.o` (or `host_http.o` / `host.o` on earlier splits).

Usage:
  python3 scripts/unit_text_budget.py [--max-mib 1.35] [--all] [zig-out/units]
"""

import argparse
import os
import re
import subprocess
import sys

TEXT_RE = re.compile(r"Section (?:\(__TEXT,\s*__text\)|__text):\s*(\d+)")
TLS_RE = re.compile(r"crypto\.tls\b")


def collect_objects(paths):
    objs = []
    for p in paths:
        if os.path.isdir(p):
            for entry in sorted(os.listdir(p)):
                if entry.endswith(".o"):
                    objs.append(os.path.join(p, entry))
        elif os.path.isfile(p):
            objs.append(p)
        else:
            raise FileNotFoundError(f"path not found: {p}")
    return objs


def measure_text_bytes(obj_path):
    out = subprocess.check_output(["size", "-m", obj_path], text=True)
    m = TEXT_RE.search(out)
    if not m:
        raise RuntimeError(f"could not parse __text section from `size -m {obj_path}`")
    return int(m.group(1))


def find_tls_symbols(obj_path):
    out = subprocess.check_output(["nm", obj_path], text=True)
    hits = []
    for line in out.splitlines():
        if TLS_RE.search(line):
            parts = line.split(None, 2)
            hits.append(parts[-1] if parts else line.strip())
    return hits


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--max-mib",
        type=float,
        default=1.35,
        help="Maximum allowed __text MiB per non-skipped unit (default: 1.35)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include bento*.o units in the __text budget check (skipped by default)",
    )
    parser.add_argument(
        "--no-check-tls",
        action="store_true",
        help="Skip the crypto.tls isolation check",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=["zig-out/units"],
        help="Mach-O .o files or directories containing .o files (default: zig-out/units)",
    )
    args = parser.parse_args(argv[1:])

    try:
        objs = collect_objects(args.paths)
    except FileNotFoundError as exc:
        print(f"unit_text_budget: {exc}", file=sys.stderr)
        return 2

    if not objs:
        print("unit_text_budget: no .o files found in given path(s)", file=sys.stderr)
        return 2

    basenames = {os.path.basename(p) for p in objs}
    tls_owner = "host_net_tls.o" if "host_net_tls.o" in basenames else ("host_http.o" if "host_http.o" in basenames else "host.o")
    max_bytes = int(args.max_mib * 1024 * 1024)

    rows = []
    over_budget = []
    tls_leaks = []

    for obj in objs:
        base = os.path.basename(obj)
        skipped = (not args.all) and base.startswith("bento") and base.endswith(".o")
        text_bytes = measure_text_bytes(obj)
        tls_hits = [] if args.no_check_tls else find_tls_symbols(obj)
        rows.append((text_bytes, base, skipped, len(tls_hits)))
        if not skipped and text_bytes > max_bytes:
            over_budget.append((base, text_bytes))
        if not args.no_check_tls and tls_hits and base != tls_owner:
            tls_leaks.append((base, tls_hits))

    print(f"=== Unit __text Budget (limit <= {args.max_mib:.2f} MiB, TLS owner: {tls_owner}) ===")
    print(f"{'Unit':<24} {'__text B':>10} {'MiB':>7}  {'TLS':>4}  Status")
    print("-" * 62)
    for text_bytes, base, skipped, n_tls in sorted(rows, reverse=True):
        mib = text_bytes / 1048576.0
        if skipped:
            status = "SKIP (bento)"
        elif text_bytes > max_bytes:
            status = f"FAIL (> {args.max_mib:.2f} MiB)"
        else:
            status = "OK"
        if not args.no_check_tls and n_tls > 0 and base != tls_owner:
            status += f" [TLS LEAK: {n_tls}]"
        print(f"{base:<24} {text_bytes:>10d} {mib:7.2f}  {n_tls:4d}  {status}")

    failed = False
    if over_budget:
        failed = True
        print(
            f"\nunit_text_budget: {len(over_budget)} unit(s) exceeded {args.max_mib:.2f} MiB __text limit:",
            file=sys.stderr,
        )
        for base, b in sorted(over_budget, key=lambda x: x[1], reverse=True):
            print(f"  {base}: {b} B ({b / 1048576.0:.2f} MiB)", file=sys.stderr)

    if tls_leaks:
        failed = True
        print(
            f"\nunit_text_budget: {len(tls_leaks)} unit(s) leaked crypto.tls outside {tls_owner}:",
            file=sys.stderr,
        )
        for base, hits in tls_leaks:
            sample = ", ".join(hits[:4]) + (f" (+{len(hits) - 4} more)" if len(hits) > 4 else "")
            print(f"  {base}: {len(hits)} symbol(s): {sample}", file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
