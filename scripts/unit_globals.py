#!/usr/bin/env python3
"""Audit Debug `.o` unit files under `-Dunits` for duplicated mutable globals / BSS / TLS.

Under `-Dunits`, every `.o` compile unit builds its own copy of every Zig global its code
reaches. Any mutable global held by more than one unit (or a `Shared`/`SharedThreadLocal`
storage symbol present in multiple units or a non-owner unit) causes split-brain state at
runtime.

Modeled on `mlx-serve/scripts/unit_globals.py`. Run on Debug `.o` files (Debug preserves
Zig symbol names) via `nm -m`:

  python3 scripts/unit_globals.py <unit.o or dir>...
  python3 scripts/unit_globals.py --allowlist scripts/unit_globals_ok.txt zig-out/units/
"""

import argparse
import os
import re
import subprocess
import sys

DATA_SECTION_RE = re.compile(r"\(__DATA,__(data|bss|common|thread_vars)\)")

DEFAULT_OWNERS = (
    "shared_cells",
    "host_http",
    "host_net_tls",
    "host_cli_ops",
    "mcp",
    "server_api_infer",
    "server_api_admin",
    "scheduler",
    "model_load_billing",
    "trunk_kld",
    "text_chat",
    "engram",
    "media",
    "kv_cache_io",
    "expert_io_tp",
    "cooler",
    "trellis",
    "qwen4",
    "qwen4_forward",
    "dsv41",
    "dsv41_forward",
    "step5",
    "step5_forward",
    "mistral5",
    "mistral5_forward",
    "bento",
    "bento_tune",
    "bento_codecs",
    "bento_qwen4",
    "bento_dsv41",
    "bento_step5",
    "bento_mistral5",
    "metallib_resolve",
)


def load_allowlist(path):
    pats, names = [], set()
    if not os.path.exists(path):
        return pats, names
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("~"):
                pats.append(re.compile(line[1:]))
            else:
                names.add(line)
    return pats, names


def is_shared_storage(sym):
    return (
        sym.startswith(("shared_cell.Shared(", "shared_cell.SharedThreadLocal(", "shared_cell.SharedImpl(", "shared_cell.SharedThreadLocalImpl("))
        and sym.endswith(").storage")
    )


def scan_object(nm_out, pats, names):
    """Yield internal mutable data/BSS/TLS symbols that are not allowlisted (Shared storage is always yielded)."""
    for line in nm_out.splitlines():
        if "non-external" not in line or not DATA_SECTION_RE.search(line):
            continue
        sym = line.split("non-external ", 1)[1].strip().lstrip("_")
        if not sym:
            continue
        if not is_shared_storage(sym):
            if sym in names or any(p.search(sym) for p in pats):
                continue
        yield sym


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


def main(argv):
    default_allow = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unit_globals_ok.txt")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allowlist", default=default_allow, help=f"Allowlist file (default: {default_allow})")
    parser.add_argument(
        "--owners",
        default=",".join(DEFAULT_OWNERS),
        help=f"Comma-separated owner unit basenames allowed to hold unit-private globals (default: {','.join(DEFAULT_OWNERS)})",
    )
    parser.add_argument("--verbose", action="store_true", help="Print scanned objects and symbol counts")
    parser.add_argument("paths", nargs="+", help="Debug .o files or directories containing .o files")
    args = parser.parse_args(argv[1:])

    try:
        objs = collect_objects(args.paths)
    except FileNotFoundError as exc:
        print(f"unit_globals: {exc}", file=sys.stderr)
        return 2

    if not objs:
        print("unit_globals: no .o files found in given path(s)", file=sys.stderr)
        return 2

    owners = {o.strip() for o in args.owners.split(",") if o.strip()}
    pats, names = load_allowlist(args.allowlist)

    held = {}
    for obj in objs:
        proc = subprocess.run(["nm", "-m", obj], capture_output=True, text=True, check=True)
        unit_name = os.path.basename(obj)
        if unit_name.endswith(".o"):
            unit_name = unit_name[:-2]
        count = 0
        for sym in scan_object(proc.stdout, pats, names):
            held.setdefault(sym, []).append(unit_name)
            count += 1
        if args.verbose:
            print(f"[unit_globals] {unit_name}: {count} tracked mutable symbol(s)")

    bad = {}
    for sym, units in held.items():
        if len(units) > 1:
            bad[sym] = units
        elif units[0] not in owners:
            bad[sym] = units

    for sym, units in sorted(bad.items()):
        preview = ", ".join(units[:4]) + ("..." if len(units) > 4 else "")
        reason = "duplicated across units" if len(units) > 1 else "non-owner unit holds private global"
        print(f"{sym}: {reason} ({len(units)} unit(s): {preview})")

    if bad:
        print(
            f"\nunit_globals: {len(bad)} forbidden mutable global(s) found. "
            "Wrap cross-unit state in Shared/SharedThreadLocal (src/shared_cell.zig), "
            "or add provably safe unit-local caches to scripts/unit_globals_ok.txt.",
            file=sys.stderr,
        )
        return 1

    if args.verbose:
        print(f"[unit_globals] OK: {len(objs)} object(s) checked, 0 duplicated/unowned globals.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
