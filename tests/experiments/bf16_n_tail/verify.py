"""Independently check non-periodic BF16 data at warp and block boundaries."""

import torch

from build_probe import load_probe
from cases import ARMS, TILE

if __name__ == "__main__":
    probe = load_probe()
    rng = torch.Generator().manual_seed(810890)
    cases = [
        (1, 1, 128),
        (17, 2, 192),
        (31, 3, 320),
        (33, 4, 128),
        (63, 5, 192),
        (64, 6, 320),
        (65, 7, 128),
        (97, 8, 192),
        (129, 9, 320),
        (65, 70, 320),
        (63, 127, 128),
        (65, 128, 192),
        (65, 129, 320),
    ]
    checked = 0
    for m, n, k in cases:
        # Scaled integers are exactly representable in BF16. Compute an
        # independent CPU integer dot product before applying the scale.
        x = torch.randint(-16, 17, (m, k), dtype=torch.int32, generator=rng)
        y = torch.randint(-16, 17, (n, k), dtype=torch.int32, generator=rng)
        ref = (x @ y.T).float() / 256
        a, b = [
            (v.float() / 16).to(device="cuda", dtype=torch.bfloat16) for v in (x, y)
        ]
        for dtype in (torch.bfloat16, torch.float32):
            for mode, name in enumerate(ARMS):
                storage = torch.full(
                    (16 + m * n + 16,), float("nan"), dtype=dtype, device="cuda"
                )
                d = storage[16:-16].view(m, n)
                probe.gemm(a, b, d, mode, *TILE)
                torch.testing.assert_close(d.cpu(), ref.to(dtype), atol=0, rtol=0)
                if not (storage[:16].isnan().all() and storage[-16:].isnan().all()):
                    raise AssertionError((m, n, k, name, dtype))
                checked += 1
    print(
        torch.cuda.get_device_name(),
        "passed",
        checked,
        "fractional-input and guard checks",
    )
