"""Match generated NoTSM GEMMs to the global store widths in their device binaries."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "cache", type=Path, help="DG_JIT_CACHE_DIR, restricted to this experiment"
)
parser.add_argument("output", type=Path)
opts = parser.parse_args()
opcode = {2: "b16", 4: "b32", 8: "b32x2", 16: "b32x4"}
report = []
coverage = set()
for cu in sorted((opts.cache / "cache").glob("kernel.*/kernel.cu")):
    spec = re.search(
        r"NTailStore(?:TC02)?<(cutlass::bfloat16_t|float), (\d+), (true|false)",
        cu.read_text(),
    )
    if not spec:
        continue
    dtype = "BF16" if spec[1] == "cutlass::bfloat16_t" else "FP32"
    elem = 2 if dtype == "BF16" else 4
    width = int(spec[2])
    checked = spec[3] == "true"
    assembly = subprocess.check_output(
        ["hgobjdump", "--line-numbers", str(cu.with_name("kernel.hgbin"))], text=True
    )
    counts = Counter(
        re.findall(r"\bvmem\.st\.(b32x4|b32x2|b32|b16)(?:\.\w+)*\s", assembly)
    )
    expected = {opcode[width * elem]}
    if checked:
        expected.add(opcode[elem])
    if set(counts) != expected:
        raise ValueError(f"{cu.parent.name}: expected {expected}, found {counts}")
    policy = "checked16" if checked else "gcd"
    coverage.add((dtype, width, policy))
    report.append(
        dict(
            kernel=cu.parent.name,
            dtype=dtype,
            width=width,
            policy=policy,
            static_opcodes=dict(counts),
        )
    )
expected_coverage = {
    (dtype, width, "gcd")
    for dtype, mx in [("BF16", 8), ("FP32", 4)]
    for width in [1, 2, 4, 8]
    if width <= mx
}
expected_coverage.update({("BF16", 8, "checked16"), ("FP32", 4, "checked16")})
if coverage != expected_coverage:
    raise ValueError(
        f"Specializations missing from cache: {expected_coverage - coverage}"
    )
opts.output.write_text(json.dumps(report, indent=2) + "\n")
print(
    f"{len(report)} compiled kernels verified; all nine policy/width/dtype combinations covered"
)
