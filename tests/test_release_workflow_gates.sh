#!/bin/bash
# sushi-test: tier=hermetic
# Static guard for .github/workflows/release.yml event gating.
#
# The release workflow doubles as (1) the tag/dispatch RELEASE pipeline and
# (2) the dry-run packaging check. It never runs on a pull request, and it runs no test tier: every check a local
# run can prove is tests/gate.sh's, and a dispatch must name the commit that gate passed on. The class of bug this
# pins: someone edits a step's `if:` and a dry run creates a tag or a GitHub release.
#
# Hermetic — parses the YAML, no network, no runners.
set -euo pipefail
cd "$(dirname "$0")/.."

# Exit 3 is run.sh's SKIP: the parse needs PyYAML, which a stock python3 lacks.
PYTHON="${SUSHI_GATE_PYTHON:-python3}"
"$PYTHON" -c 'import yaml' 2> /dev/null || { echo "SKIP: needs PyYAML (python3 -m pip install pyyaml)"; exit 3; }

"$PYTHON" - <<'EOF'
import os, re, shlex, subprocess, sys, yaml

FAIL = 0
def check(cond, msg):
    global FAIL
    if cond:
        print(f"PASS {msg}")
    else:
        print(f"FAIL {msg}")
        FAIL = 1

wf_path = os.environ.get("SUSHI_RELEASE_WORKFLOW", ".github/workflows/release.yml")
wf_text = open(wf_path).read()
wf = yaml.safe_load(wf_text)

# YAML 1.1 parses the bare key `on` as boolean True.
triggers = wf.get("on", wf.get(True, {}))
check("pull_request" not in triggers, "no pull_request trigger")
# A release is cut only by release.sh's dispatch, which carries the commit the local gate passed on; a pushed tag
# would cut a commit no gate saw.
check(set(triggers) == {"workflow_dispatch"}, f"workflow_dispatch is the only trigger, not {sorted(triggers)}")

job = wf["jobs"]["build"]

steps = {s.get("name", ""): s for s in job["steps"]}

def step_if(name):
    check(name in steps, f"step exists: {name}")
    return str(steps.get(name, {}).get("if", ""))

# Release-only steps must be OFF for a dry run.
rel_if = step_if("Create Release")
check("!inputs.dry_run" in rel_if, "Create Release gated off for a dry run")
check("!inputs.dry_run" in step_if("Create tag"), "tag creation gated off for a dry run")

# ── The pre_release checkbox exists so a build can be cut WITHOUT consuming the
# version: it tags v<MAJOR.MINOR.PATCH>-pre-release.<n>, so the plain version is
# still there to cut later. Two halves, both load-bearing:
#   - the suffix must be applied where the tag is MINTED (the version step), not
#     at the release step, or the tag consumes the number anyway;
#   - the release must still be created as a DRAFT and must NOT set `prerelease`
#     itself — flipping that flag is a deliberate manual step.
inputs = triggers.get("workflow_dispatch", {}).get("inputs", {})
check("pre_release" in inputs, "workflow_dispatch offers a pre_release checkbox")
check(inputs.get("pre_release", {}).get("default") in (False, "false"),
      "pre_release defaults to OFF")
version_step = next((s for s in job["steps"] if s.get("id") == "version"), {})
check("inputs.pre_release" in str(version_step.get("run", "")),
      "the pre-release suffix is applied where the tag is minted")
check("-pre-release" in str(version_step.get("run", "")),
      "the pre-release tag suffix is spelled in the version step")
check("is_dev_semver" in str(version_step.get("run", "")),
      "the version step accepts -dev[N] under pre_release")
rel_with = steps.get("Create Release", {}).get("with", {})
check(rel_with.get("draft") in (True, "true"),
      "the release is still created as a draft")
check("prerelease" not in rel_with,
      "the workflow never sets the prerelease flag itself (manual, by design)")

# Without the Apple secrets the release ships ad-hoc signed: every Developer ID step is gated on the
# secrets being present, and packaging falls back to an ad-hoc signature instead of failing.
check("steps.signing.outputs.enabled" in step_if("Import signing certificate"),
      "certificate import runs only when the Apple secrets exist")
check("steps.signing.outputs.enabled" in step_if("Notarize CLI"),
      "notarization runs only when the Apple secrets exist")
check("SIGNING_IDENTITY=-" in str(steps.get("Package CLI binary", {}).get("run", "")),
      "packaging ad-hoc signs when there is no Developer ID")
# The hardened runtime enforces library validation, which rejects ad-hoc libraries (no Team ID): an ad-hoc binary
# signed with it cannot load its own libmlxc. Only the Developer ID arm may pass --options runtime.
pkg = str(steps.get("Package CLI binary", {}).get("run", ""))
sign_lines = [l for l in pkg.splitlines() if "codesign --force" in l]
check(sign_lines and all("RUNTIME_FLAG" in l and "--options runtime" not in l for l in sign_lines)
      and "RUNTIME_FLAG=()" in pkg, "the hardened runtime is applied only with a Developer ID")

sushi_builds = [s for s in job["steps"]
                    if s.get("name") == "Build sushi (Zig)"]
check(len(sushi_builds) == 1, "exactly one sushi release-artifact build")
check(any("-Dgit-sha=${{ github.sha }}" in str(s.get("run", ""))
          for s in sushi_builds),
      "release sushi build passes -Dgit-sha=${{ github.sha }}")

# The NAX static guard runs in the release pipeline itself: a cache-miss rebuild
# on the release runner is the stage that ships in the tarball.
nax_steps = [s for s in job["steps"]
             if "test_mlx_staged_nax.sh" in str(s.get("run", ""))]
check(len(nax_steps) == 1, "NAX metallib static guard step present")
check(nax_steps and "if" not in nax_steps[0],
      "NAX guard unconditional (runs on every event)")

# A public release must not ship a tracked file naming a development box's directories.
path_steps = [s for s in job["steps"]
              if "test_no_local_paths.sh" in str(s.get("run", ""))]
check(len(path_steps) == 1, "local-path guard step present")
check(path_steps and "if" not in path_steps[0],
      "local-path guard unconditional (runs on every event)")

# A dry run's output must be uploaded as an artifact.
upload = [s for s in job["steps"]
          if s.get("uses", "").startswith("actions/upload-artifact")]
check(any("inputs.dry_run" in str(s.get("if", "")) for s in upload),
      "artifact upload covers a dry run")
check("pull_request" not in wf_text,
      "release.yml has no pull_request branch left")

# ── SemVer. build.zig.zon's `.version` is the one version source; the version
# step sources release.sh so a dispatch applies the same checks release.sh
# does, and no version comes from the clock.
version_run = str(version_step.get("run", ""))
check("release.sh" in version_run and "build.zig.zon" in version_run,
      "the version step reads build.zig.zon through release.sh")
check("release_version" in version_run, "the version step checks the CHANGELOG heading")
check("date +%y" not in wf_text and "date -u +%y" not in wf_text,
      "no version is computed from the date")

import subprocess, tempfile
def sh(script, *args):
    r = subprocess.run(["bash", "-c", 'source ./release.sh; ' + script, "sh", *args],
                       capture_output=True, text=True)
    return r.returncode, r.stdout.strip()

zon = re.search(r'\.version\s*=\s*"([^"]*)"', open("build.zig.zon").read())
# Between releases the version may carry `-dev` or `-devN`; release.sh and release.yml refuse it until the release step drops it.
check(zon is not None and sh('is_semver "$1"', re.sub(r"-dev[0-9]*$", "", zon.group(1)))[0] == 0,
      "build.zig.zon's version is MAJOR.MINOR.PATCH, or that plus -dev or -devN")

with tempfile.TemporaryDirectory() as d:
    def release_version(heading, zon_version):
        cl, zf = os.path.join(d, "CHANGELOG.md"), os.path.join(d, "build.zig.zon")
        open(cl, "w").write(f"# Changelog\n\n{heading}\n\n- a bullet\n\n## v0.9.0 — Older\n")
        open(zf, "w").write(f'.{{\n    .name = .sushi,\n    .version = "{zon_version}",\n}}\n')
        return sh('release_version "$1" "$2"', cl, zf)
    check(release_version("## v1.0.0 — First", "1.0.0") == (0, "1.0.0"),
          "a v1.0.0 heading matching build.zig.zon is the release version")
    check(release_version("## v26.9.1 — CalVer", "1.0.0")[0] != 0,
          "a 26.9.x CHANGELOG heading is refused")
    check(release_version("## v26.9.1 — CalVer", "26.9")[0] != 0,
          "a two-part version is refused")
    check(release_version("## Unreleased", "1.0.0")[0] != 0,
          "an Unreleased top entry is refused even with an older version below it")
    check(release_version("## v1.1.0 — Next", "1.0.0")[0] != 0,
          "a heading that disagrees with build.zig.zon is refused")
    check(release_version("## v1.9.0-dev1 — Dev", "1.9.0-dev1")[0] != 0,
          "a -dev1 version is refused for a final release")
    def prerelease_ver(zon_version):
        zf = os.path.join(d, "build.zig.zon")
        open(zf, "w").write(f'.{{\n    .name = .sushi,\n    .version = "{zon_version}",\n}}\n')
        return sh('remote_prerelease_tags() { :; }; prerelease_version "$1"', zf)
    check(prerelease_ver("1.9.0-dev1") == (0, "1.9.0-dev1"),
          "prerelease_version keeps a -dev1 version verbatim")
    check(prerelease_ver("1.9.0") == (0, "1.9.0-pre-release.1"),
          "prerelease_version appends -pre-release.1 to bare SemVer")
    check(prerelease_ver("1.9.0-dev0")[0] != 0,
          "prerelease_version refuses -dev0")

# ── Third-party attribution must travel WITH the binary. The shipped binary
# links Apache-2.0 code (MTPLX/dflash/oMLX Metal kernels, a port of jinja.cpp), and
# section 4 conditions redistribution on the recipient getting the license text
# and the NOTICE attributions. Nothing pinned that those files leave the repo,
# and for months they did not: the packaging path shipped the binary alone.
def staging_cp_files(run_script):
    """Repo-root files copied into $STAGING by non-comment `cp` commands in a shell run block."""
    joined = re.sub(r"\\\n", " ", run_script)
    copied = set()
    for raw_line in joined.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|")
        lexer.commenters = "#"
        try:
            toks = list(lexer)
        except ValueError:
            continue
        cmds, cur = [], []
        for tok in toks:
            if tok in (";", "&&", "||", "&", "|"):
                if cur:
                    cmds.append(cur)
                    cur = []
            else:
                cur.append(tok)
        if cur:
            cmds.append(cur)
        for cmd in cmds:
            if not cmd or cmd[0] != "cp":
                continue
            positional = []
            after_dd = False
            for arg in cmd[1:]:
                if not after_dd and arg == "--":
                    after_dd = True
                    continue
                if not after_dd and arg.startswith("-"):
                    continue
                positional.append(arg)
            if len(positional) < 2:
                continue
            dest = positional[-1]
            if dest in ("$STAGING", "$STAGING/", "${STAGING}", "${STAGING}/"):
                for src in positional[:-1]:
                    copied.add(os.path.normpath(src))
            elif dest.startswith(("$STAGING/", "${STAGING}/")):
                target = dest.split("/", 1)[1]
                if "/" not in target and len(positional) == 2 and os.path.normpath(positional[0]) == target:
                    copied.add(target)
    return copied

_pkg = str(steps.get("Package CLI binary", {}).get("run", ""))
_staged_files = staging_cp_files(_pkg)
for f in ("LICENSE", "LICENSE-APACHE-2.0", "NOTICE"):
    check(f in _staged_files, f"release.yml packages {f} into $STAGING via cp")
# Self-test: removing NOTICE from the cp command (while keeping comments mentioning NOTICE) or
# commenting out the cp line must fail the guard.
_pkg_no_notice = re.sub(r"(?m)^(\s*cp\b[^\n]*?)\bNOTICE\b", r"\1", _pkg)
check("NOTICE" in _pkg_no_notice and "NOTICE" not in staging_cp_files(_pkg_no_notice),
      "attribution guard rejects Package CLI binary when NOTICE is dropped from cp despite comments")
_pkg_commented = re.sub(r"(?m)^(\s*)(cp\b[^\n]*\bNOTICE\b)", r"\1# \2", _pkg)
check("NOTICE" not in staging_cp_files(_pkg_commented),
      "attribution guard ignores commented-out cp commands")
check("NOTICE" not in staging_cp_files('cp LICENSE LICENSE-APACHE-2.0 "$STAGING/" # NOTICE\n'),
      "attribution guard ignores inline # comments mentioning NOTICE")
# ── sushibar, bento, and sushi.metallib ship beside sushi: copied, signed (for binaries) with the same identity, verified.
check(any(l.startswith("cp ") and "sushibar" in l for l in _pkg.splitlines()), "release.yml packages sushibar into the CLI tarball")
check(any(l.startswith("cp ") and "bento" in l for l in _pkg.splitlines()), "release.yml packages bento into the CLI tarball")
check(any("sushi.metallib" in l and "$STAGING/lib/" in l for l in _pkg.splitlines()), "release.yml packages sushi.metallib into the CLI tarball")
check('--sign "$SIGNING_IDENTITY" "$STAGING/sushibar"' in _pkg, "release.yml signs sushibar like sushi")
check('--verbose=2 "$STAGING/sushibar"' in _pkg, "release.yml verifies sushibar's signature")
check('--sign "$SIGNING_IDENTITY" "$STAGING/bento"' in _pkg, "release.yml signs bento like sushi")
check('--verbose=2 "$STAGING/bento"' in _pkg, "release.yml verifies bento's signature")
# ── A host that runs a release as its engine checks the tarball's sha256; it must ship with every release.
package_run = str(steps.get("Package CLI binary", {}).get("run", ""))
check("guest.json" not in package_run and "--guest-manifest" not in package_run,
      "the tarball ships no guest.json: the engine dylib is the one way a host runs sushi")
tarball = "sushi-bin-macos-arm64.tar.gz"
sha_steps = [s for s in job["steps"]
             if "shasum -a 256" in str(s.get("run", "")) and f"{tarball}.sha256" in str(s.get("run", ""))]
check(len(sha_steps) == 1 and "if" not in sha_steps[0], "every build writes the tarball's .sha256")
check(f"{tarball}.sha256" in str(rel_with.get("files", "")), "the release publishes the .sha256")
check(any(f"{tarball}.sha256" in str(s.get("with", {}).get("path", "")) for s in upload),
      "dry-run artifacts carry the .sha256")

# The packaging step copies them, so a tree without them cannot cut a release.
for f in ("LICENSE", "LICENSE-APACHE-2.0", "NOTICE"):
    check(os.path.isfile(f), f"{f} exists at the repo root")

# ── mlx-serve's engine rides the same tarball (its licenses, signing, notarization and dylib hygiene): built without
# MLX for the shipped Cooler archs (qwen4, dsv41, hy4flash, mistral5 — never step5/glm5/mimo2), beside sushi.metallib, with
# zero libwebp/libsharpyuv staging, its entry symbol exported, and system-only dylib linkage verified.
build_run = str(sushi_builds[0].get("run", "")) if sushi_builds else ""
check(re.search(r"zig build engine-dylib\b.*-Denable-mlx=false.*-Darchs=qwen4,dsv41,hy4flash,mistral5\b.*-p zig-out/engine", build_run) is not None,
      "the release builds the engine dylib without MLX for qwen4,dsv41,hy4flash,mistral5 into zig-out/engine")
check('cp zig-out/engine/lib/libsushi_engine.dylib "$STAGING/lib/"' in package_run, "the engine dylib ships in lib/")
check("libwebp" not in package_run and "libsharpyuv" not in package_run and "brew --prefix webp" not in package_run,
      "Package CLI binary stages zero libwebp/libsharpyuv dylibs and never runs brew --prefix webp")
check("_mlx_serve_engine_v1" in package_run, "the packaged engine dylib is checked for its entry symbol")
hygiene_run = str(steps.get("Verify staged dylib hygiene", {}).get("run", ""))
check('$STAGING/lib/libsushi_engine.dylib' in hygiene_run and '*libmlx*' in hygiene_run and '*libwebp*' in hygiene_run,
      "staged dylib hygiene rejects MLX, libc++, and webp/sharpyuv references in libsushi_engine.dylib")

# An attribution must point at a file a reader of this tree can open.
def expand_braces(p):
    m = re.search(r"\{([^}]*)\}", p)
    if not m:
        return [p]
    return [q for alt in m.group(1).split(",")
            for q in expand_braces(p[:m.start()] + alt + p[m.end():])]
notice_paths = set(re.findall(r"\b(?:src|lib|tests|scripts)/[A-Za-z0-9_./{},-]*[A-Za-z0-9_}/]",
                              open("NOTICE").read()))
for p in sorted(notice_paths):
    for q in expand_braces(p):
        check(os.path.exists(q), f"NOTICE names an existing path: {q}")

# ── The tests are the local gate's (tests/gate.sh, once, on the exact commit); the runner proves only what a clean
# checkout alone can. A dispatch names the commit the gate passed on, and a run that builds any other refuses before
# it sets anything up, so a stale record cannot cut a different commit.
check(not any("test-host" in str(s.get("uses", "")) for s in job["steps"]), "release.yml runs no test tier action")
check(not any(re.search(r"zig build (test|test-host|test-build|lint|ubench)\b", str(s.get("run", ""))) for s in job["steps"]),
      "release.yml runs no zig test, lint or ubench step")
check(not any("hermetic_guards" in str(s.get("run", "")) for s in job["steps"]), "release.yml runs no hermetic guards")
# A dry run (packaging only, no tag, no release) needs no gate sha; every other run needs the one it builds.
check("gate_sha" in inputs, "workflow_dispatch offers a gate_sha input")
gate_steps = [s for s in job["steps"] if "inputs.gate_sha" in str(s.get("env", ""))]
check(len(gate_steps) == 1, "one step checks the gate sha")
gate_step = gate_steps[0] if gate_steps else {}
gate_env = gate_step.get("env", {})
check("if" not in gate_step, "the gate sha check runs on every run")
check(gate_env.get("GATE_SHA") == "${{ inputs.gate_sha }}" and gate_env.get("DRY_RUN") == "${{ inputs.dry_run }}",
      "the gate sha step reads the gate_sha and dry_run inputs")
def gate_check(dry_run, gate_sha, built="c" * 40):
    r = subprocess.run(["bash", "-ec", str(gate_step.get("run", "exit 9"))], capture_output=True, text=True,
                       env={**os.environ, "DRY_RUN": dry_run, "GATE_SHA": gate_sha, "GITHUB_SHA": built})
    return r.returncode
check(gate_check("false", "c" * 40) == 0, "a release run whose gate sha is the commit built goes on")
check(gate_check("false", "d" * 40) != 0, "a release run whose gate sha is another commit fails")
check(gate_check("false", "") != 0, "a release run without a gate sha fails")
check(gate_check("true", "") == 0, "a dry run without a gate sha goes on")
names = [s.get("name", "") for s in job["steps"]]
check(gate_step.get("name") in names and names.index(gate_step.get("name")) < names.index("Set up the build"),
      "the gate sha is checked before the build is set up")

# The Zig build cache: restored before the release build, keyed on the toolchain, submodules, Xcode (zig caches
# configure-time SDK paths) and build/metallib inputs — omitting build.zig.zon while `.dependencies = .{}` so every
# release's version bump hits the warm cache, with a restore-keys fallback on the toolchain+submodules+Xcode prefix.
zig_cache = [s for s in job["steps"] if s.get("uses", "").startswith("actions/cache")]
check(len(zig_cache) == 1, "one Zig cache step")
zc = zig_cache[0].get("with", {}) if zig_cache else {}
check(".zig-cache" in str(zc.get("path", "")) and "~/.cache/zig" in str(zc.get("path", "")),
      "the Zig cache holds .zig-cache and ~/.cache/zig")
zc_prefix = "zig-cache-${{ hashFiles('scripts/fetch-zig.sh') }}-${{ steps.setup.outputs.submodules }}-${{ steps.setup.outputs.xcode }}-"
zc_key = str(zc.get("key", ""))
check(zc_key.startswith(zc_prefix) and "build.zig'" in zc_key and "build.zig.zon" not in zc_key,
      "the Zig cache key omits build.zig.zon and starts with the toolchain/submodules/Xcode prefix")
check(zc_prefix in [l.strip() for l in str(zc.get("restore-keys", "")).splitlines() if l.strip()],
      "the Zig cache has a restore-keys fallback on the toolchain/submodules/Xcode prefix")
check(re.search(r'\.dependencies\s*=\s*\.\{\s*\}', open("build.zig.zon").read()) is not None,
      "build.zig.zon has empty .dependencies (revisit zig-cache key if Zig deps are added)")
check(next((s for s in job["steps"] if s.get("name") == "Set up the build"), {}).get("id") == "setup",
      "the setup step's outputs feed the cache key")
check(names.index(zig_cache[0].get("name")) < names.index("Build sushi (Zig)") if zig_cache else False,
      "the Zig cache is restored before the build")

# The composite setup-build action: caches .zig-toolchain keyed by runner + fetch-zig.sh before running fetch-zig.sh,
# and includes patches/*.patch and scripts/build-mlx.sh in the mlx-stage cache key.
setup_action = yaml.safe_load(open(".github/actions/setup-build/action.yml"))
setup_steps = setup_action["runs"]["steps"]
setup_names = [s.get("name", "") for s in setup_steps]
zig_tc_cache = [s for s in setup_steps if s.get("uses", "").startswith("actions/cache") and str(s.get("with", {}).get("path", "")).strip() == ".zig-toolchain"]
check(len(zig_tc_cache) == 1, "setup-build caches .zig-toolchain")
check(str(zig_tc_cache[0].get("with", {}).get("key", "")) == "zig-toolchain-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('scripts/fetch-zig.sh') }}" if zig_tc_cache else False,
      "the .zig-toolchain cache key hashes runner OS/arch and scripts/fetch-zig.sh")
check(setup_names.index(zig_tc_cache[0].get("name")) < setup_names.index("Install Zig (pinned)") if zig_tc_cache and "Install Zig (pinned)" in setup_names else False,
      "the .zig-toolchain cache is restored before Install Zig")

mlx_cache = [s for s in setup_steps if s.get("uses", "").startswith("actions/cache") and str(s.get("with", {}).get("path", "")).strip() == "lib/mlx"]
check(len(mlx_cache) == 1, "setup-build caches lib/mlx")
mlx_key = str(mlx_cache[0].get("with", {}).get("key", "")) if mlx_cache else ""
check("'patches/*.patch'" in mlx_key
      and "'scripts/build-mlx.sh'" in mlx_key
      and "steps.mlxpin.outputs.mlx" in mlx_key
      and "steps.mlxpin.outputs.mlxc" in mlx_key
      and "steps.mlxpin.outputs.xcode" in mlx_key,
      "the mlx-stage cache key includes mlx, mlxc, patches/*.patch, scripts/build-mlx.sh, and xcode")
check(setup_names.index(mlx_cache[0].get("name")) < setup_names.index("Build mlx + mlx-c (NAX-enabled)") if mlx_cache and "Build mlx + mlx-c (NAX-enabled)" in setup_names else False,
      "the mlx-stage cache is restored before building mlx")

# ── Release tag ordering, notarization verification, and staged dylib hygiene (M-81, M-82).
# 1. The git tag must be created and pushed only AFTER packaging, dylib hygiene checks,
#    notarization, and tarball creation succeed — and before Create Release — so a failed
#    package/hygiene/notarization run never leaves an orphan tag behind.
hygiene_step = steps.get("Verify staged dylib hygiene", {})
notary_step = steps.get("Notarize CLI", {})
tag_step = steps.get("Create tag", {})
check(bool(hygiene_step), "step exists: Verify staged dylib hygiene")
check(bool(hygiene_step) and "if" not in hygiene_step,
      "Verify staged dylib hygiene is unconditional (runs on dry runs too)")

required_order = [
    "Package CLI binary",
    "Verify staged dylib hygiene",
    "Notarize CLI",
    "Package CLI tarball",
    "Create tag",
    "Create Release",
]
check(all(n in names for n in required_order),
      "all release ordering steps exist")
if all(n in names for n in required_order):
    idxs = [names.index(n) for n in required_order]
    check(idxs == sorted(idxs),
          f"tag push strictly follows packaging, dylib hygiene, notarization, and tarball creation (before Create Release): {required_order}")

tag_run = str(tag_step.get("run", ""))
check("git tag" in tag_run and "git push origin" in tag_run,
      "Create tag creates and pushes the release tag")

# 2. Notarization must explicitly capture JSON output, require status == Accepted, dump
#    notarytool log diagnostics on failure, and verify signed binaries with codesign --verify --deep --strict.
notary_run = str(notary_step.get("run", ""))
check("--output-format json" in notary_run, "Notarize CLI requests JSON output from notarytool")
check("Accepted" in notary_run, "Notarize CLI explicitly asserts Accepted status")
check("notarytool log" in notary_run, "Notarize CLI fetches notarytool log diagnostics on rejection")
check("codesign --verify --deep --strict" in notary_run,
      "Notarize CLI verifies signed staged binaries with codesign --verify --deep --strict")

# Self-test: execute the actual Notarize CLI run script against stub xcrun + codesign binaries.
with tempfile.TemporaryDirectory() as d:
    bin_dir = os.path.join(d, "bin")
    staging = os.path.join(d, "sushi-macos-arm64")
    os.makedirs(os.path.join(staging, "lib"))
    os.makedirs(bin_dir)
    for rel in ("sushi", "sushibar", "bento", "lib/libmlx.dylib", "lib/libsushi_engine.dylib"):
        open(os.path.join(staging, rel), "w").write("stub")
    open(os.path.join(d, "sushi-cli.zip"), "w").write("zip")

    xcrun_stub = os.path.join(bin_dir, "xcrun")
    open(xcrun_stub, "w").write(
        "#!/bin/bash\n"
        "echo \"$*\" >> \"$STUB_LOG\"\n"
        "if [ \"$1\" = notarytool ] && [ \"$2\" = submit ]; then\n"
        "  printf '%s\\n' \"$STUB_NOTARY_JSON\"\n"
        "  exit \"${STUB_NOTARY_RC:-0}\"\n"
        "fi\n"
        "if [ \"$1\" = notarytool ] && [ \"$2\" = log ]; then\n"
        "  echo '{\"issues\":[{\"message\":\"stub notarization issue\"}]}'\n"
        "  exit 0\n"
        "fi\n"
        "exit 2\n"
    )
    os.chmod(xcrun_stub, 0o755)

    codesign_stub = os.path.join(bin_dir, "codesign")
    open(codesign_stub, "w").write(
        "#!/bin/bash\n"
        "echo \"codesign $*\" >> \"$STUB_LOG\"\n"
        "exit \"${STUB_CODESIGN_RC:-0}\"\n"
    )
    os.chmod(codesign_stub, 0o755)

    def run_notary(json_body, notary_rc=0, codesign_rc=0):
        log_path = os.path.join(d, "calls.log")
        open(log_path, "w").close()
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "APPLE_ID": "test@example.com",
            "APPLE_ID_PASSWORD": "app-password",
            "APPLE_TEAM_ID": "TEAM123456",
            "STUB_LOG": log_path,
            "STUB_NOTARY_JSON": json_body,
            "STUB_NOTARY_RC": str(notary_rc),
            "STUB_CODESIGN_RC": str(codesign_rc),
        }
        r = subprocess.run(["bash", "-c", notary_run], cwd=d, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr, open(log_path).read()

    rc, out, log = run_notary('{"id":"sub-ok","status":"Accepted"}')
    check(rc == 0 and "notarytool log" not in log
          and "codesign --verify --deep --strict --verbose=2 sushi-macos-arm64/sushi" in log
          and "codesign --verify --deep --strict --verbose=2 sushi-macos-arm64/sushibar" in log
          and "codesign --verify --deep --strict --verbose=2 sushi-macos-arm64/bento" in log
          and "codesign --verify --deep --strict --verbose=2 sushi-macos-arm64/lib/libmlx.dylib" in log,
          "notarization self-test: Accepted status + valid codesign passes and verifies binaries & dylibs")

    rc, out, log = run_notary('{"id":"sub-bad","status":"Invalid"}')
    check(rc != 0 and "notarytool log sub-bad" in log and "stub notarization issue" in out,
          "notarization self-test: Invalid status fails and dumps notarytool log diagnostics")

    rc, out, log = run_notary('{"id":"sub-rej","status":"Rejected"}')
    check(rc != 0 and "notarytool log sub-rej" in log,
          "notarization self-test: Rejected status fails and dumps notarytool log diagnostics")

    rc, out, log = run_notary('{"id":"sub-ok","status":"Accepted"}', codesign_rc=1)
    check(rc != 0,
          "notarization self-test: Accepted status still fails if codesign --verify fails")

    rc, out, log = run_notary('{"id":"sub-err","status":"Accepted"}', notary_rc=1)
    check(rc != 0,
          "notarization self-test: non-zero notarytool submit exit fails")

# 3. Staged dylib hygiene check (otool -L) across sushi, sushibar, bento, and lib/*.dylib (M-82).
hygiene_run = str(hygiene_step.get("run", ""))
check("otool -L" in hygiene_run, "Verify staged dylib hygiene runs otool -L")
check("chmod u+w" in _pkg and "libwebp" not in _pkg and "libsharpyuv" not in _pkg,
      "Package CLI binary makes staged dylibs writable and ships zero libwebp/libsharpyuv")

# Self-test: execute the actual Verify staged dylib hygiene script against stub otool output.
with tempfile.TemporaryDirectory() as d:
    bin_dir = os.path.join(d, "bin")
    staging = os.path.join(d, "sushi-macos-arm64")
    os.makedirs(os.path.join(staging, "lib"))
    os.makedirs(bin_dir)
    for rel in ("sushi", "sushibar", "bento", "lib/libmlx.dylib", "lib/libsushi_engine.dylib"):
        open(os.path.join(staging, rel), "w").write("stub")

    otool_stub = os.path.join(bin_dir, "otool")
    open(otool_stub, "w").write(
        "#!/bin/bash\n"
        "[ \"$1\" = -L ] || exit 2\n"
        "target=\"$2\"\n"
        "echo \"${target}:\"\n"
        "if [ \"$target\" = \"${STUB_BAD_TARGET:-}\" ]; then\n"
        "  printf '\\t%s (compatibility version 1.0.0, current version 1.0.0)\\n' \"$STUB_BAD_DEP\"\n"
        "fi\n"
        "case \"$target\" in\n"
        "  */sushi)\n"
        "    printf '\\t/System/Library/Frameworks/Metal.framework/Versions/A/Metal (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    printf '\\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    printf '\\t@executable_path/lib/libmlxc.dylib (compatibility version 0.0.0, current version 0.0.0)\\n'\n"
        "    ;;\n"
        "  */sushibar)\n"
        "    printf '\\t/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit (compatibility version 45.0.0, current version 45.0.0)\\n'\n"
        "    printf '\\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    ;;\n"
        "  */bento)\n"
        "    printf '\\t/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    printf '\\t/System/Library/Frameworks/Metal.framework/Versions/A/Metal (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    printf '\\t/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation (compatibility version 300.0.0, current version 300.0.0)\\n'\n"
        "    printf '\\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    ;;\n"
        "  */lib/libmlx.dylib)\n"
        "    printf '\\t@rpath/libmlx.dylib (compatibility version 0.0.0, current version 0.0.0)\\n'\n"
        "    printf '\\t@rpath/libjaccl.dylib (compatibility version 0.0.0, current version 0.0.0)\\n'\n"
        "    printf '\\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    ;;\n"
        "  */lib/libsushi_engine.dylib)\n"
        "    printf '\\t@rpath/libsushi_engine.dylib (compatibility version 0.0.0, current version 0.0.0)\\n'\n"
        "    printf '\\t/System/Library/Frameworks/Metal.framework/Versions/A/Metal (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    printf '\\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1.0.0)\\n'\n"
        "    ;;\n"
        "esac\n"
    )
    os.chmod(otool_stub, 0o755)

    def run_hygiene(bad_target="", bad_dep=""):
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "STUB_BAD_TARGET": bad_target,
            "STUB_BAD_DEP": bad_dep,
        }
        r = subprocess.run(["bash", "-c", hygiene_run], cwd=d, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    rc, out = run_hygiene()
    check(rc == 0, "dylib hygiene self-test: clean system/@executable_path/@loader_path/@rpath references pass")

    for target, dep, label in (
        ("sushi-macos-arm64/sushi", "/opt/homebrew/opt/webp/lib/libwebp.7.dylib", "/opt/homebrew in sushi"),
        ("sushi-macos-arm64/sushi", "@executable_path/lib/libwebp.dylib", "@executable_path/lib/libwebp.dylib in sushi"),
        ("sushi-macos-arm64/sushi", "@executable_path/lib/libsharpyuv.dylib", "@executable_path/lib/libsharpyuv.dylib in sushi"),
        ("sushi-macos-arm64/lib/libsushi_engine.dylib", "@loader_path/libwebp.dylib", "@loader_path/libwebp.dylib in libsushi_engine.dylib"),
        ("sushi-macos-arm64/lib/libsushi_engine.dylib", "@rpath/libmlxc.dylib", "@rpath/libmlxc.dylib in libsushi_engine.dylib"),
        ("sushi-macos-arm64/lib/libsushi_engine.dylib", "/usr/lib/libc++.1.dylib", "/usr/lib/libc++.1.dylib in libsushi_engine.dylib"),
        ("sushi-macos-arm64/sushibar", "/usr/local/lib/libfoo.dylib", "/usr/local in sushibar"),
        ("sushi-macos-arm64/bento", "/opt/homebrew/opt/webp/lib/libwebp.7.dylib", "/opt/homebrew in bento"),
        ("sushi-macos-arm64/bento", "@rpath/libmlxc.dylib", "@rpath/libmlxc.dylib in bento"),
        ("sushi-macos-arm64/bento", "@executable_path/lib/libmlxc.dylib", "@executable_path/lib/libmlxc.dylib in bento"),
        ("sushi-macos-arm64/bento", "@loader_path/libmlx.dylib", "@loader_path/libmlx.dylib in bento"),
        ("sushi-macos-arm64/bento", "/usr/lib/libc++.1.dylib", "/usr/lib/libc++.1.dylib in bento"),
        ("sushi-macos-arm64/bento", "@executable_path/lib/libwebp.dylib", "@executable_path/lib/libwebp.dylib in bento"),
        ("sushi-macos-arm64/lib/libmlx.dylib", "/usr/local/opt/mlx/lib/libmlx.dylib", "/usr/local in libmlx.dylib"),
        ("sushi-macos-arm64/sushi", "/Users/runner/work/sushi/lib/libbad.dylib", "/Users/ path in sushi"),
        ("sushi-macos-arm64/lib/libmlx.dylib", "/Library/Frameworks/Custom.framework/Custom", "non-system /Library path in dylib"),
    ):
        rc, out = run_hygiene(target, dep)
        check(rc != 0 and dep in out and target in out,
              f"dylib hygiene self-test: rejects {label}")

    open(os.path.join(staging, "lib/libwebp.dylib"), "w").write("stub")
    rc, out = run_hygiene()
    check(rc != 0 and "libwebp.dylib" in out, "dylib hygiene self-test: rejects staged lib/libwebp.dylib")
    os.remove(os.path.join(staging, "lib/libwebp.dylib"))

    os.remove(os.path.join(staging, "bento"))
    rc, out = run_hygiene()
    check(rc != 0 and "bento" in out, "dylib hygiene self-test: fails if staged bento is missing")
    open(os.path.join(staging, "bento"), "w").write("stub")

    os.remove(os.path.join(staging, "sushibar"))
    rc, out = run_hygiene()
    check(rc != 0, "dylib hygiene self-test: fails if an expected staged binary is missing")

sys.exit(FAIL)
EOF
