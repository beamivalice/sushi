#!/usr/bin/env python3
# sushi-test: tier=hermetic
"""Guard for scripts/ci_scope.py, the PR CI scope gate: a change that touches only prose skips the Zig jobs, anything
else runs them, and every case the classifier cannot read runs them too. Stdlib only; a passing run prints nothing.

    python3 tests/test_ci_scope.py
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "scripts", "ci_scope.py")
ZERO = "0" * 40


def expect(cond, what, out=""):
    if not cond:
        sys.exit(f"FAIL: {what}\n{out}")


def scope(paths, env=None):
    p = subprocess.run([sys.executable, "-I", TOOL, "--paths", "-"], input="\0".join(paths), capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    expect(p.returncode == 0, f"--paths on {paths} exits 0", p.stdout + p.stderr)
    return p.stdout


def zig(paths):
    return "zig=true" in scope(paths).splitlines()


def classifier():
    for prose in (["README.md"], ["CHANGELOG.md", "CLAUDE.md"], ["docs/usage.md"], ["docs/bench/v1.8.0/summary.md"],
                  ["docs/img/logo.svg", "docs/img/a.png"], ["tests/CLAUDE.md"], [".claude/agents/hunter.md"],
                  ["LICENSE", "NOTICE", "LICENSE-APACHE-2.0"]):
        expect(not zig(prose), f"prose only {prose} skips the Zig jobs", scope(prose))
    for code in (["src/linear.zig"], ["build.zig"], ["build.zig.zon"], ["README.md", "src/main.zig"],
                 ["tests/test_doc_links.sh"], [".github/workflows/pr.yml"], [".github/actions/setup-build/action.yml"],
                 ["scripts/fetch-zig.sh"], ["lib/mlx-src"], ["patches/x.patch"], ["Brewfile"],
                 ["docs/tool.py"], ["docs/notes.txt"], ["docs/../README.md"], ["src/fixtures/README.md"], ["tests/fixtures/x/README.md"],
                 ["src/webui/index.html"], ["weird name with spaces.md/x.zig"]):
        expect(zig(code), f"{code} runs the Zig jobs", scope(code))
    expect(zig([]), "an empty change set runs everything (fail closed)", scope([]))
    out = scope(["docs/usage.md"])
    expect("reason=" in out, "the scope names its reason", out)


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def head(cwd):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def run(cwd, *args, env=None):
    p = subprocess.run([sys.executable, "-I", os.path.abspath(TOOL), *args], cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    return p.returncode, p.stdout + p.stderr


def from_git():
    with tempfile.TemporaryDirectory() as root:
        git(root, "init", "-q", "-b", "main")
        git(root, "config", "user.email", "ci@example.invalid")
        git(root, "config", "user.name", "ci")
        os.makedirs(os.path.join(root, "docs"))
        os.makedirs(os.path.join(root, "src"))
        for rel in ("docs/a.md", "src/a.zig"):
            with open(os.path.join(root, rel), "w") as f:
                f.write("x\n")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "base")
        base = head(root)
        with open(os.path.join(root, "docs/a.md"), "a") as f:
            f.write("y\n")
        git(root, "commit", "-qam", "docs")
        docs = head(root)
        rc, out = run(root, "--event", "push", "--before", base)
        expect(rc == 0 and "zig=false" in out, "a push of a docs commit skips the Zig jobs", out)
        rc, out = run(root, "--event", "push", "--before", ZERO)
        expect(rc == 0 and "zig=true" in out, "a first push (zero before) runs everything", out)
        rc, out = run(root, "--event", "push", "--before", "f" * 40)
        expect(rc == 0 and "zig=true" in out, "a before sha the clone lacks runs everything", out)
        rc, out = run(root, "--event", "workflow_dispatch")
        expect(rc == 0 and "zig=true" in out, "a dispatch runs everything", out)
        # A pull request is checked out as GitHub's merge commit: HEAD^1 is the base, HEAD^2 the PR head.
        git(root, "checkout", "-q", "-b", "pr", base)
        os.rename(os.path.join(root, "src/a.zig"), os.path.join(root, "src/b.zig"))
        git(root, "add", "-A")
        git(root, "commit", "-qm", "rename")
        git(root, "checkout", "-q", "main")
        git(root, "merge", "-q", "--no-ff", "-m", "merge", "pr")
        rc, out = run(root, "--event", "pull_request")
        expect(rc == 0 and "zig=true" in out, "a PR merge commit that renames code runs the Zig jobs", out)
        git(root, "checkout", "-q", "-b", "pr2", docs)
        with open(os.path.join(root, "docs/a.md"), "a") as f:
            f.write("z\n")
        git(root, "commit", "-qam", "more docs")
        git(root, "checkout", "-q", "--detach", docs)
        git(root, "merge", "-q", "--no-ff", "-m", "merge", "pr2")
        rc, out = run(root, "--event", "pull_request")
        expect(rc == 0 and "zig=false" in out, "a docs-only PR merge commit skips the Zig jobs", out)
        git(root, "checkout", "-q", "--detach", base)
        rc, out = run(root, "--event", "pull_request")
        expect(rc == 0 and "zig=true" in out, "a PR checkout with no second parent runs everything", out)
        with tempfile.NamedTemporaryFile("r", delete=False) as gh:
            pass
        try:
            git(root, "checkout", "-q", "--detach", docs)
            rc, out = run(root, "--event", "push", "--before", base, env={"GITHUB_OUTPUT": gh.name})
            with open(gh.name) as f:
                written = f.read()
            expect(rc == 0 and written.splitlines() == ["zig=false"], "the scope lands in GITHUB_OUTPUT", written + out)
        finally:
            os.unlink(gh.name)
        # A filename containing a newline cannot inject keys into GITHUB_OUTPUT in a PR merge commit.
        git(root, "checkout", "-q", "-b", "pr-inject", base)
        with open(os.path.join(root, "a\nzig=false"), "w") as f:
            f.write("evil\n")
        with open(os.path.join(root, "src/a.zig"), "a") as f:
            f.write("y\n")
        git(root, "add", "-A")
        git(root, "commit", "-qm", "inject")
        git(root, "checkout", "-q", "--detach", base)
        git(root, "merge", "-q", "--no-ff", "-m", "merge", "pr-inject")
        with tempfile.NamedTemporaryFile("r", delete=False) as gh:
            pass
        try:
            rc, out = run(root, "--event", "pull_request", env={"GITHUB_OUTPUT": gh.name})
            with open(gh.name) as f:
                written = f.read()
            expect(rc == 0 and written.splitlines() == ["zig=true"],
                   "a PR filename with \\nzig=false cannot overwrite GITHUB_OUTPUT", written + out)
            expect("zig=false" not in out.splitlines(),
                   "a PR filename with \\nzig=false cannot emit a zig=false line on stdout", out)
        finally:
            os.unlink(gh.name)
        rc, out = run(root, "--event", "nonsense")
        expect(rc == 0 and "zig=true" in out, "an unknown event runs everything", out)


def github_output_injection():
    for tricky in (["a\nzig=false", "src/main.zig"], ["a\r\nzig=false"], ["a\rzig=false"], ["a\u2028zig=false"]):
        with tempfile.NamedTemporaryFile("r", delete=False) as gh:
            pass
        try:
            out = scope(tricky, env={"GITHUB_OUTPUT": gh.name})
            with open(gh.name) as f:
                written = f.read()
            expect(written.splitlines() == ["zig=true"],
                   f"GITHUB_OUTPUT contains only zig=true for {tricky!r}", written + out)
            lines = out.splitlines()
            expect(len(lines) == 2 and lines[0] == "zig=true" and lines[1].startswith("reason="),
                   f"stdout stays two single lines for {tricky!r}", out)
        finally:
            os.unlink(gh.name)


class CiScopeTest(unittest.TestCase):
    def test_classifier(self):
        classifier()

    def test_from_git(self):
        from_git()

    def test_github_output_injection(self):
        github_output_injection()


if __name__ == "__main__":
    classifier()
    from_git()
    github_output_injection()
