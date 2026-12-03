# Fixed-M/K families: compact decode/verification, prefill, projection/MLP,
# short-K output-bound, and a partial M tile. Sweep every integer, incl. controls.
# (M, K, N_max). --n-max overrides all endpoints for extended runs.
SHAPES = [
    (16, 7168, 256),
    (32, 4096, 256),
    (64, 1536, 256),
    (128, 5120, 256),
    (256, 7168, 256),
    (512, 4096, 384),
    (1024, 2048, 384),
    (2048, 128, 512),
    (2048, 4096, 512),
    (4096, 256, 1024),
    (4096, 7168, 512),
    (4609, 1024, 512),
    (2048, 7168, 4098),
    (8192, 128, 8198),
]
ARMS = ("native", "checked16", "gcd")
TILE = (64, 128, 64, 32, 32)
