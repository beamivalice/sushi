#!/usr/bin/env python3
"""Static acyclic DAG checker for Sushi's 5-layer `src/bento/` domain hierarchy.

Layers under `src/bento/`:
  core/      (Layer 0) — pure utilities, safetensors, Metal ctx, pool, shard/pack IO
  codecs/    (Layer 1) — trellis search, GPTQ/affine, FAST6/8 dense, MXFP8, vision_affine
  pipeline/  (Layer 2) — convert, hessians, rate_plan, cooler_ops, stq_driver
  arch/      (Layer 3) — per-architecture pack/fold drivers (strictly isolated by arch family)
  tune/      (parallel) — standalone `bento_tune.o` trainer domain (may only import `core/` + `tune/`)
  top-level  (root.zig, cli.zig, ubench.zig, tune_unit.zig)

Usage:
  python3 scripts/bento_dag.py [--bento-dag]
"""

import argparse
import os
import re
import sys

IMP_RE = re.compile(r'@import\(\s*"([^"]+)"\s*\)')

NAMED_MODULES = {
    "sushi_mxfp8": "src/bento/codecs/mxfp8.zig",
    "sushi_encoder": "src/bento/root.zig",
    "sushi_bento": "src/bento/root.zig",
}

ARCH_FAMILIES = ("qwen4", "dsv41", "hy4", "step5", "mistral5")


def strip_line_comments(text):
    out = []
    for line in text.splitlines():
        in_str = False
        esc = False
        cut = len(line)
        for i, ch in enumerate(line):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                cut = i
                break
        out.append(line[:cut])
    return "\n".join(out)


def file_imports(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    cleaned = strip_line_comments(raw)
    edges = []
    for m in IMP_RE.finditer(cleaned):
        spec = m.group(1)
        line = cleaned.count("\n", 0, m.start()) + 1
        if spec.endswith(".zig"):
            target = os.path.normpath(os.path.join(os.path.dirname(path), spec))
            if target.startswith("src/") and os.path.exists(target):
                edges.append((target, line))
        elif spec in NAMED_MODULES:
            target = NAMED_MODULES[spec]
            if os.path.exists(target):
                edges.append((target, line))
    return edges


def all_bento_zig_files():
    files = []
    for root, dirs, names in os.walk("src/bento"):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if name.endswith(".zig"):
                files.append(os.path.normpath(os.path.join(root, name)))
    return files


def tarjan_sccs(nodes, adj):
    index = {}
    lowlink = {}
    on_stack = set()
    stack = []
    sccs = []
    next_index = 0

    for start in nodes:
        if start in index:
            continue
        call_stack = [(start, iter(adj.get(start, ())))]
        index[start] = lowlink[start] = next_index
        next_index += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if w not in index:
                    index[w] = lowlink[w] = next_index
                    next_index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, iter(adj.get(w, ()))))
                elif w in on_stack:
                    if index[w] < lowlink[v]:
                        lowlink[v] = index[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def _bento_layer(path):
    """Classify a `src/bento/**/*.zig` file into (layer, arch_family_or_none)."""
    rel = path[len("src/bento/"):]
    if "/" not in rel:
        return ("top", None)
    sub, base = rel.split("/", 1)
    if sub == "arch":
        for fam in ARCH_FAMILIES:
            if base == f"{fam}.zig" or base.startswith(f"{fam}_"):
                return ("arch", fam)
        return ("arch", base)
    return (sub, None)


def check_bento_dag():
    """Verify `src/bento/**/*.zig` forms an acyclic layered DAG with zero upward or cross-arch edges."""
    bento_files = all_bento_zig_files()
    bento_set = set(bento_files)
    adj = {}
    violations = []
    allowed_targets = {
        "core": {"core"},
        "codecs": {"core", "codecs"},
        "pipeline": {"core", "codecs", "pipeline"},
        "arch": {"core", "codecs", "pipeline", "arch"},
        "tune": {"core", "tune"},
        "top": {"top", "core", "codecs", "pipeline", "arch", "tune"},
    }
    for p in bento_files:
        src_layer, src_fam = _bento_layer(p)
        targets = []
        for t, line in file_imports(p):
            if t not in bento_set:
                continue
            targets.append(t)
            dst_layer, dst_fam = _bento_layer(t)
            if dst_layer not in allowed_targets.get(src_layer, set()):
                violations.append(f"{p}:{line}: upward/forbidden edge ({src_layer} -> {dst_layer}) -> {t}")
            elif src_layer == "arch" and dst_layer == "arch" and src_fam != dst_fam:
                violations.append(f"{p}:{line}: cross-arch edge ({src_fam} -> {dst_fam}) -> {t}")
        adj[p] = targets
    sccs = [sorted(c) for c in tarjan_sccs(bento_files, adj) if len(c) > 1]

    # Also check `tune_unit.zig` closure stays strictly within `core/` + `tune/`.
    if "src/bento/tune_unit.zig" in bento_set:
        seen = {"src/bento/tune_unit.zig"}
        stack = ["src/bento/tune_unit.zig"]
        while stack:
            cur = stack.pop()
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
                    layer, _ = _bento_layer(nxt)
                    if layer not in ("core", "tune"):
                        violations.append(f"src/bento/tune_unit.zig: forbidden transitive import ({layer}) -> {nxt}")

    return bento_files, sccs, violations


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bento-dag", action="store_true", help="Fail (exit 1) if src/bento/**/*.zig has any cycle, upward layer edge, or cross-arch import")
    parser.parse_args(argv)

    bento_files, sccs, violations = check_bento_dag()
    print(f"bento DAG: {len(bento_files)} files, {len(sccs)} SCCs > 1, {len(violations)} layer/cross-arch violations")
    for s in sccs:
        print(f"  SCC ({len(s)}): {s}")
    for v in violations:
        print(f"  {v}")
    return 1 if (sccs or violations) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
