"""Opt-in dense BF16 NT on M890P. Each output has one ordered K reduction."""

from ._C import (
    bf16_gemm_nt_batch_invariant as bf16_gemm_nt,
    supports_batch_invariant_nt_shape as supports_nt_shape,
)

__all__ = ["bf16_gemm_nt", "supports_nt_shape"]
