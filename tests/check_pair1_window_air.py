#!/usr/bin/env python3
# sushi-test: tier=tool
"""Compare PAIR1 window specialization in an emitted sushi_trellis_rg_simd[_p0of*].metal unit.

Run with an optional path to the generated Metal file (unsharded
`sushi_trellis_rg_simd.metal` or shard 0 `sushi_trellis_rg_simd_p0of*.metal`). When
omitted, locates the newest emitted unit under `.zig-cache/o`. The offline
compiler sees literal function constants in place of Metal's PSO specialization.
No device or checkpoint is needed.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def compile_pair(source, rates, mask, reference=False):
    # Gate and up have the same active cases. Bind the remaining geometry
    # identically so the only variable is the window expression.
    bitmap = sum(1 << ((n - 16) // 2) for n in rates)
    ints = {0: 1, 1: 2, 2: 1, 3: 8, 4: 2048, 5: 1024, 7: 64,
            37: mask, 46: bitmap, 47: bitmap}

    def bind(match):
        kind, slot = match.groups()
        value = ints.get(int(slot), 0) if kind == "I" else int(slot in ("11", "12"))
        return f"{match[0].split(' [[')[0]} = {value};"

    code, fc_hits = re.subn(
        r"constant (?:int|bool) FC_([IB])(\d+) \[\[function_constant\(\d+\)\]\];",
        bind, source,
    )
    if fc_hits == 0:
        raise ValueError("no function_constant declarations found to specialize")
    if reference:
        # Independent fixed masks for the two surviving switch cases.
        code, win_hits = re.subn(
            r"#define TRELLIS_WIN_MASK_N\(N\).*",
            "#define TRELLIS_WIN_MASK_N(N) ((N) == 24u ? 0xffffu : 0x3ffffu)",
            code,
        )
        if win_hits == 0:
            raise ValueError("missing TRELLIS_WIN_MASK_N(N) macro for reference comparison")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pair.metal"
        path.write_text(code)
        ir = path.with_suffix(".ll")
        subprocess.run([
            "xcrun", "-sdk", "macosx", "metal", "-std=metal4.1", "-S", "-emit-llvm",
            "-Wno-unused-const-variable", "-Wno-unused-function", "-Wno-unused-variable",
            str(path), "-o", str(ir),
        ], check=True)
        body = re.search(
            r"^define [^\n]*@sushi_k_sushi_trellis_rg_pair__[^\n]*\n(.*?)^}",
            ir.read_text(), re.M | re.S,
        )
        if not body:
            raise ValueError("missing PAIR1 rate-group entry in AIR")
        return re.sub(r"!\d+", "!id", body[1])


def extract_k0(text):
    if not re.search(r"^namespace k_0 \{", text, re.M):
        raise ValueError("missing `namespace k_0 {` in Metal unit (pass shard p0of* or unsharded sushi_trellis_rg_simd.metal)")
    end = "} // namespace k_0"
    if end in text:
        return text.split(end, 1)[0] + end + "\n"
    nxt = re.search(r"^namespace k_(?!0\b)\d+ \{", text, re.M)
    return text[: nxt.start()] if nxt else text


def default_unit_path():
    repo_root = Path(__file__).resolve().parent.parent
    cache_o = repo_root / ".zig-cache" / "o"
    candidates = [
        *cache_o.glob("*/sushi_trellis_rg_simd_p0of*.metal"),
        *cache_o.glob("*/sushi_trellis_rg_simd.metal"),
    ]
    if not candidates:
        raise FileNotFoundError(
            "no emitted sushi_trellis_rg_simd[_p0of*].metal found under .zig-cache/o; "
            "run `zig build sushi-metallib` or pass a path argument"
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main(path=None):
    target = Path(path) if path else default_unit_path()
    source = extract_k0(target.read_text())
    for rates, mask in [((24,), 0xffff), ((48,), 0x3ffff), ((24, 48), 0x40000)]:
        mixed = compile_pair(source, rates, 0x40000)
        fixed = compile_pair(source, rates, mask, reference=len(rates) == 2)
        if mixed != fixed:
            raise AssertionError(f"window selection changed AIR for {rates}")
        for n, literal in [(24, 65535), (48, 262143)]:
            if (n in rates) != bool(re.search(rf"\b{literal}\b", mixed)):
                raise AssertionError(f"unexpected extraction mask for {rates}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
