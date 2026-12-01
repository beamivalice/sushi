#!/usr/bin/env python3
# sushi-test: tier=hermetic
"""Guard for scripts/ci_legs.py, which splits `zig build test` across the PR CI legs (.github/workflows/pr.yml): every run
step of a plan lands in exactly one leg, a test binary no leg names lands in the last, a leg that names a binary the plan
lacks or that is left with no step fails, the workflow's matrix lists the script's legs, and the workflow gates `mlx` on
`scope` and hash-pins PyYAML. Uses PyYAML when available, falling back to macOS ruby; a passing run prints nothing.

    python3 tests/test_ci_legs.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOL = os.path.join(ROOT, "scripts", "ci_legs.py")


def expect(cond, what, out=""):
    if not cond:
        sys.exit(f"FAIL: {what}\n{out}")


def run(*args):
    p = subprocess.run([sys.executable, "-I", TOOL, *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def legs():
    rc, out, err = run("--list")
    expect(rc == 0, "--list exits 0", err)
    return out.split()


def plan_file(root, binaries):
    steps = []
    for b in binaries:
        for i in range(2):
            steps.append({"step": f"{b}-step{i}", "binary": f"tests/{b}", "metallib": False, "env": []})
    path = os.path.join(root, "plan.json")
    with open(path, "w") as f:
        json.dump(steps, f)
    return path


def steps_of(plan, leg):
    rc, out, err = run("--plan", plan, "--leg", leg)
    expect(rc == 0, f"leg {leg} exits 0", err)
    args = out.split()
    expect(all(a.startswith("-Dtest-step=") for a in args), f"leg {leg} prints only -Dtest-step args", out)
    return [a.split("=", 1)[1] for a in args]


def partition():
    names = legs()
    expect(len(names) >= 2, "there are legs", " ".join(names))
    rc, out, err = run("--binaries")
    expect(rc == 0, "--binaries exits 0", err)
    named = [line.split("\t") for line in out.splitlines()]
    binaries = [b for _, b in named] + ["test-brand-new"]
    with tempfile.TemporaryDirectory() as root:
        plan = plan_file(root, binaries)
        seen = {}
        for leg in names:
            for step in steps_of(plan, leg):
                expect(step not in seen, f"step {step} is in legs {seen.get(step)} and {leg}")
                seen[step] = leg
        with open(plan) as f:
            every = {s["step"] for s in json.load(f)}
        expect(set(seen) == every, "every step lands in a leg", str(every - set(seen)))
        expect(seen["test-brand-new-step0"] == names[-1], "a binary no leg names lands in the last leg", str(seen))
        for leg, binary in named:
            expect(seen[f"{binary}-step0"] == leg, f"{binary} runs in its own leg {leg}", str(seen))


def refusals():
    rc, out, err = run("--binaries")
    first = out.splitlines()[0].split("\t")
    with tempfile.TemporaryDirectory() as root:
        plan = plan_file(root, ["test-other"])
        rc, out, err = run("--plan", plan, "--leg", first[0])
        expect(rc != 0 and first[1] in err, "a leg naming a binary the plan lacks fails, naming it", out + err)
        rc, out, err = run("--plan", plan, "--leg", "no-such-leg")
        expect(rc != 0 and "no-such-leg" in err, "an unknown leg fails, naming it", out + err)


def load_yaml(path):
    try:
        import yaml
    except ImportError:
        p = subprocess.run(
            ["ruby", "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))", path],
            capture_output=True, text=True,
        )
        expect(p.returncode == 0, f"ruby YAML parser loads {path}", p.stderr)
        return json.loads(p.stdout)
    with open(path) as f:
        return yaml.safe_load(f)


def workflow():
    wf = load_yaml(os.path.join(ROOT, ".github", "workflows", "pr.yml"))
    got = wf["jobs"]["test"]["strategy"]["matrix"]["leg"]
    expect(got == legs(), "pr.yml's test matrix lists ci_legs.py's legs in order", f"{got} != {legs()}")
    mlx = wf["jobs"]["mlx"]
    mlx_needs = mlx.get("needs", [])
    if isinstance(mlx_needs, str):
        mlx_needs = [mlx_needs]
    expect("scope" in mlx_needs, "pr.yml's mlx job depends on scope", str(mlx))
    mlx_if = str(mlx.get("if", ""))
    expect("needs.scope.outputs.zig" in mlx_if, "pr.yml's mlx job gates on scope.outputs.zig", mlx_if)
    guard_runs = "\n".join(str(s.get("run", "")) for s in wf["jobs"]["guards"]["steps"])
    if "pip install" in guard_runs:
        expect("--require-hashes" in guard_runs and "PyYAML==" in guard_runs,
               "pr.yml pins PyYAML version and hashes for pip install", guard_runs)


class CiLegsTest(unittest.TestCase):
    def test_partition(self):
        partition()

    def test_refusals(self):
        refusals()

    def test_workflow(self):
        workflow()


if __name__ == "__main__":
    partition()
    refusals()
    workflow()
