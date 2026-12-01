#!/usr/bin/env python3
"""PR CI scope: which jobs a change needs. Prints `zig=true|false` and `reason=...` (and appends them to
$GITHUB_OUTPUT when set). Prose alone (root markdown, docs/ markdown and images, tests/CLAUDE.md, .claude/ markdown,
the license files) skips the Zig jobs: no Zig test reads it, and the hermetic guards that do read it always run.
Anything else, and anything this script cannot read, runs everything.

    scripts/ci_scope.py --event pull_request           # GitHub's merge commit: HEAD^1...HEAD
    scripts/ci_scope.py --event push --before <sha>    # before...HEAD
    scripts/ci_scope.py --paths -                       # NUL-separated paths on stdin (tests)
"""
import argparse
import os
import subprocess
import sys

ZERO = "0" * 40
PROSE_FILES = {"LICENSE", "LICENSE-APACHE-2.0", "NOTICE", "tests/CLAUDE.md"}
PROSE_TREES = {"docs/": (".md", ".png", ".svg"), ".claude/": (".md",)}


def is_prose(path):
    if path in PROSE_FILES:
        return True
    if "/" not in path:
        return path.endswith(".md")
    return any(path.startswith(tree) and path.endswith(suffixes) for tree, suffixes in PROSE_TREES.items())


def classify(paths):
    if not paths:
        return True, "no changed paths read: run everything"
    code = [p for p in paths if not is_prose(p)]
    if code:
        return True, f"{len(code)} of {len(paths)} changed paths are not prose, first {code[0]}"
    return False, f"all {len(paths)} changed paths are prose"


def diff(base):
    p = subprocess.run(["git", "diff", "-z", "--name-only", "--no-renames", f"{base}...HEAD"], capture_output=True)
    if p.returncode != 0:
        return None
    return [s.decode("utf-8", "surrogateescape") for s in p.stdout.split(b"\0") if s]


def base_for(event, before):
    if event == "pull_request":
        return "HEAD^1" if has_rev("HEAD^2") else None
    if event == "push" and before and before != ZERO and has_rev(f"{before}^{{commit}}"):
        return before
    return None


def has_rev(rev):
    return subprocess.run(["git", "rev-parse", "--verify", "--quiet", rev], capture_output=True).returncode == 0


def changed(args):
    if args.paths == "-":
        return [p for p in sys.stdin.read().split("\0") if p], ""
    base = base_for(args.event, args.before)
    if base is None:
        return None, f"no diff base for event {args.event!r}: run everything"
    paths = diff(base)
    if paths is None:
        return None, f"git diff {base}...HEAD failed: run everything"
    return paths, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="")
    ap.add_argument("--before", default="")
    ap.add_argument("--paths", help="'-' reads NUL-separated paths from stdin")
    args = ap.parse_args()
    paths, why = changed(args)
    zig, reason = (True, why) if paths is None else classify(paths)
    lines = [f"zig={'true' if zig else 'false'}", f"reason={reason}"]
    print("\n".join(lines))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
