#!/usr/bin/env python3
# sushi-test: tier=tool
"""Compare PAIR1 window specialization in an emitted sushi_exl3_rg_simd.metal unit.

Run with the path to the generated Metal file as the only argument. The offline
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

    code = re.sub(
        r"constant (?:int|bool) FC_([IB])(\d+) \[\[function_constant\(\d+\)\]\];",
        bind, source,
    )
    if reference:
        # Independent fixed masks for the two surviving switch cases.
        code = re.sub(
            r"#define EXL3_WIN_MASK_N\(N\).*",
            "#define EXL3_WIN_MASK_N(N) ((N) == 24u ? 0xffffu : 0x3ffffu)",
            code,
        )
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
            r"^define [^\n]*@sushi_k_sushi_exl3_rg_pair__[^\n]*\n(.*?)^}",
            ir.read_text(), re.M | re.S,
        )
        if not body:
            raise ValueError("missing PAIR1 rate-group entry in AIR")
        return re.sub(r"!\d+", "!id", body[1])


def main(path):
    source = Path(path).read_text().split("namespace k_1 {")[0]
    for rates, mask in [((24,), 0xffff), ((48,), 0x3ffff), ((24, 48), 0x40000)]:
        mixed = compile_pair(source, rates, 0x40000)
        fixed = compile_pair(source, rates, mask, reference=len(rates) == 2)
        if mixed != fixed:
            raise AssertionError(f"window selection changed AIR for {rates}")
        for n, literal in [(24, 65535), (48, 262143)]:
            if (n in rates) != bool(re.search(rf"\b{literal}\b", mixed)):
                raise AssertionError(f"unexpected extraction mask for {rates}")


if __name__ == "__main__":
    main(sys.argv[1])
