#!/usr/bin/env python3
# sushi-test: tier=tool
"""Folder map printer for docs/testsuite.md (`--map`).

    python3 tests/suite_guards.py --map [--root DIR]

The arch-test scope guard moved to the Zig AST linter (`scripts/lint/arch_test_scope.zig`),
run automatically by `zig build lint` and `tests/test_lint.sh`.
"""
import argparse
import glob
import os
import re
import sys


def blank(text, keep_strings):
    """The text with comments (and, unless keep_strings, string and char contents) replaced by spaces, newlines kept."""
    out = list(text)
    i, n = 0, len(text)

    def wipe(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            wipe(i, j)
            i = j
        elif c == "\\" and text.startswith("\\\\", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            if not keep_strings:
                wipe(i, j)
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            if not keep_strings:
                wipe(i + 1, min(j, n))
            i = j + 1
        else:
            i += 1
    return "".join(out)


TEST_HEAD = re.compile(r'(?<![\w.@])test\s*(?:"(\s*)"|[A-Za-z_]\w*)?\s*\{')


def tests_of(text):
    """(name or None, start, end) of every test block, found on a view whose strings are blanked."""
    shape = blank(text, False)
    named = blank(text, True)
    found = []
    for m in TEST_HEAD.finditer(shape):
        depth, k = 1, m.end()
        while k < len(shape) and depth:
            depth += {"{": 1, "}": -1}.get(shape[k], 0)
            k += 1
        name = None
        if m.group(1) is not None:
            q = shape.index('"', m.start(), m.end())
            name = named[q + 1 : q + 1 + len(m.group(1))]
        found.append((name, m.start(), k))
    return found, named


def zig_files(root, dirs, recurse):
    for d in dirs:
        base = os.path.join(root, d)
        if not os.path.isdir(base):
            continue
        for dp, dn, fn in os.walk(base):
            if not recurse:
                dn[:] = []
            dn.sort()
            for f in sorted(fn):
                if f.endswith(".zig"):
                    yield os.path.relpath(os.path.join(dp, f), root)


PACK_MARKS = ("SkipZigTest", "getenv", "packPath")


def folders_of(root):
    rows = [
        ("src", "shared (every model)"),
        ("src/exl3", "shared (the sushi_exl3 module)"),
        ("src/encoder", "shared (the encoder, `-Dmodel=enc`)"),
    ]
    src_dir = os.path.join(root, "src")
    if os.path.isdir(src_dir):
        for name in sorted(os.listdir(src_dir)):
            full = os.path.join(src_dir, name)
            if not os.path.isdir(full):
                continue
            if os.path.exists(os.path.join(full, "arch.zig")) or os.path.exists(os.path.join(full, "arch_tests.zig")):
                rows.append((f"src/{name}", name))
    return rows


def host_files(root):
    listed = set()
    for path in sorted(glob.glob(os.path.join(root, "src/tests_host*.zig"))):
        with open(path) as f:
            text = f.read()
        listed |= {"src/" + p for p in re.findall(r'_ = @import\("([^"]+\.zig)"\);', text)}
    # An arch_tests.zig lists its own host files in `pub const host_tests = .{ @import("<file>.zig"), ... };`.
    for arch_zig in glob.glob(os.path.join(root, "src/*/arch_tests.zig")):
        with open(arch_zig) as f:
            block = re.search(r"pub const host_tests = \.\{(.*?)\n\};", f.read(), re.S)
        folder = os.path.basename(os.path.dirname(arch_zig))
        listed |= {f"src/{folder}/{p}" for p in re.findall(r'@import\("([^"/]+\.zig)"\)', block.group(1) if block else "")}
    # build.zig runs every <arch>/<arch>_bill.zig in the host tier too.
    bills = {os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(os.path.join(root, "src")) for f in fs if f.endswith("_bill.zig")}
    return listed | bills


def tier_of(rel, body, host):
    """host: a src/tests_host.zig file. pack: the body reads an env var or skips. gpu: the body needs Metal. cpu: the rest.
    A test that skips only inside a helper counts as gpu or cpu."""
    if rel in host:
        return "host"
    if any(k in body for k in PACK_MARKS):
        return "pack"
    return "gpu" if "requireGpu" in body else "cpu"


def folder_map(root):
    host = host_files(root)
    rows = []
    for d, model in folders_of(root):
        counts = {"host": 0, "gpu": 0, "pack": 0, "cpu": 0}
        files = 0
        for rel in zig_files(root, [d], d != "src"):
            with open(os.path.join(root, rel)) as f:
                text = f.read()
            found, named = tests_of(text)
            files += any(n is not None for n, _, _ in found)
            for name, a, b in found:
                if name is not None:
                    counts[tier_of(rel, named[a:b], host)] += 1
        rows.append((d, model, files, counts))
    out = ["| folder | model | test files | host | gpu | pack | cpu | tests |", "|---|---|---|---|---|---|---|---|"]
    for d, model, files, c in rows:
        out.append(f"| `{d}/` | {model} | {files} | {c['host']} | {c['gpu']} | {c['pack']} | {c['cpu']} | {sum(c.values())} |")
    tot = {k: sum(r[3][k] for r in rows) for k in rows[0][3]}
    out.append(f"| total | | {sum(r[2] for r in rows)} | {tot['host']} | {tot['gpu']} | {tot['pack']} | {tot['cpu']} | {sum(tot.values())} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--map", action="store_true", help="print the folder map table")
    args = ap.parse_args()
    if args.map:
        print(folder_map(args.root))
        return
    sys.exit(0)


if __name__ == "__main__":
    main()
