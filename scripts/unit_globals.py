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

DATA_SECTION_RE = re.compile(r"\(__DATA(?:_DIRTY)?,__(data|bss|common|thread_vars)\)")
COMMON_SECTION_RE = re.compile(r"\(common\)\s+")
SYM_LINKAGE_RE = re.compile(r"\b(?:non-external|private external|external)\s+(.+)$")
SHARED_STORAGE_RE = re.compile(
    r"(?:^|\.)shared_cell\.Shared(ThreadLocal)?(?:Impl)?\([^,]+,\"([^\"]+)\".*\)\.storage$"
)
SHARED_STORAGE_FALLBACK_RE = re.compile(
    r"(?:^|\.)shared_cell\.Shared(?:ThreadLocal)?(?:Impl)?\(.*\)\.storage$"
)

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
    "qwen4_attn",
    "dsv41",
    "dsv41_forward",
    "dsv41_kld_aux",
    "step5",
    "step5_forward",
    "mistral5",
    "mistral5_forward",
    "glimmer",
    "glimmer_forward",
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


def canonical_shared_storage(sym):
    """Return canonical cell key if `sym` is a `Shared` / `SharedThreadLocal` backing storage symbol, else None."""
    m = SHARED_STORAGE_RE.search(sym)
    if m:
        kind = "tls" if m.group(1) else "global"
        return f"shared_cell:{kind}:{m.group(2)}"
    if SHARED_STORAGE_FALLBACK_RE.search(sym):
        return sym
    return None


def is_shared_storage(sym):
    return canonical_shared_storage(sym) is not None


def scan_object(nm_out, pats, names, stats=None):
    """Yield mutable data/BSS/TLS/common symbols not allowlisted (Shared storage is always yielded, canonicalized)."""
    for line in nm_out.splitlines():
        if "(undefined)" in line:
            continue
        if not DATA_SECTION_RE.search(line) and not COMMON_SECTION_RE.search(line):
            continue
        m = SYM_LINKAGE_RE.search(line)
        if not m:
            continue
        sym = m.group(1).strip().lstrip("_")
        if not sym:
            continue
        if stats is not None:
            stats["raw"] += 1
        shared_key = canonical_shared_storage(sym)
        if shared_key is not None:
            yield shared_key
            continue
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


def run_self_test(allowlist_path):
    pats, names = load_allowlist(allowlist_path)
    cases = [
        ("DATA_DIRTY global caught", "0000000000000000 (__DATA_DIRTY,__data) non-external _foo.dirty_state\n", ["foo.dirty_state"]),
        ("private external global caught", "0000000000000000 (__DATA,__bss) private external _foo.exported_global\n", ["foo.exported_global"]),
        ("external global caught", "0000000000000000 (__DATA,__data) external _foo.pub_global\n", ["foo.pub_global"]),
        ("tentative common global caught", "0000000000000008 (common) external _foo_common\n", ["foo_common"]),
        ("undefined extern ignored", "                 (undefined) external _foo_extern\n", []),
        ("user json_* module not masked by stdlib regex", "0000000000000000 (__DATA,__bss) non-external _json_parser.global_state\n", ["json_parser.global_state"]),
        ("user time_* module not masked by stdlib regex", "0000000000000000 (__DATA,__bss) non-external _time_sync.clock_offset\n", ["time_sync.clock_offset"]),
        ("user l_* module not masked by Mach-O local regex", "0000000000000000 (__DATA,__bss) non-external _l_cache.state\n", ["l_cache.state"]),
        ("nonce_* not masked by once_ latch regex", "0000000000000000 (__DATA,__bss) non-external _auth.nonce_counter\n", ["auth.nonce_counter"]),
        ("real stdlib and Mach-O labels stay allowlisted", (
            "0000000000000000 (__DATA,__bss) non-external _Io.Threaded.global_single_threaded_instance\n"
            "0000000000000000 (__DATA,__bss) non-external _c.dummy_execute_header\n"
            "0000000000000000 (__DATA,__bss) non-external ltmp4\n"
            "0000000000000000 (__DATA,__data) non-external ___jmptab_42\n"
            "0000000000000000 (__DATA,__bss) non-external l___unnamed_1\n"
            "0000000000000000 (__DATA,__bss) non-external _tensor_host.shared_cell.SharedImpl(Foo,\"x\"[0..1],.{},true).cached\n"
            "0000000000000000 (__DATA,__bss) non-external _shared_cell.SharedImpl(Foo,\"spaced\"[0..6],.{ .x = 0, .y = 1 },true).cached\n"
        ), []),
    ]
    for desc, nm_out, want in cases:
        got = list(scan_object(nm_out, pats, names))
        assert got == want, f"unit_globals self-test failed ({desc}): got {got!r}, want {want!r}"

    # Shared storage with different module prefixes (and spaces in Zig struct initializers)
    # must canonicalize to the same key and collide.
    sa = list(scan_object('0000000000000000 (__DATA,__bss) non-external _shared_cell.SharedImpl(Foo,"my_cell"[0..7],.{ .x = 0 },false).storage\n', pats, names))
    sb = list(scan_object('0000000000000000 (__DATA,__bss) non-external _tensor_host.shared_cell.SharedImpl(tensor_host.Foo,"my_cell"[0..7],.{ .x = 0 },false).storage\n', pats, names))
    assert sa == ["shared_cell:global:my_cell"] and sa == sb, f"shared canonicalization failed: {sa!r} vs {sb!r}"
    stls = list(scan_object('0000000000000000 (__DATA,__thread_vars) non-external _shared_cell.SharedThreadLocalImpl(u64,"my_tls"[0..6],0,false).storage\n', pats, names))
    assert stls == ["shared_cell:tls:my_tls"], f"shared TLS canonicalization failed: {stls!r}"
    return 0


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
    parser.add_argument("--allow-empty", action="store_true", help="Allow scanning objects with 0 raw mutable symbols (stripped/ReleaseFast)")
    parser.add_argument("--self-test", action="store_true", help="Run built-in guard regression tests and exit")
    parser.add_argument("paths", nargs="*", help="Debug .o files or directories containing .o files")
    args = parser.parse_args(argv[1:])

    if args.self_test:
        return run_self_test(args.allowlist)

    if not args.paths:
        print("unit_globals: at least one .o file or directory is required", file=sys.stderr)
        return 2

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
    stats = {"raw": 0}
    for obj in objs:
        proc = subprocess.run(["nm", "-m", obj], capture_output=True, text=True, check=True)
        unit_name = os.path.basename(obj)
        if unit_name.endswith(".o"):
            unit_name = unit_name[:-2]
        count = 0
        for sym in scan_object(proc.stdout, pats, names, stats=stats):
            held.setdefault(sym, []).append(unit_name)
            count += 1
        if args.verbose:
            print(f"[unit_globals] {unit_name}: {count} tracked mutable symbol(s)")

    if stats["raw"] == 0 and not args.allow_empty:
        print(
            "unit_globals: 0 raw mutable symbols found across all scanned objects — "
            "pass Debug .o files (ReleaseFast/stripped .o files hide internal globals).",
            file=sys.stderr,
        )
        return 2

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
