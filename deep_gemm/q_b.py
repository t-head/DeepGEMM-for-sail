"""One-time weight preparation for the PPU Q_B producer.

The input rows must already use the Mega projected [D/16,H,16] order.
The returned weights are exclusively for fp8_gemm_nt_q_b, including its
raw BF16 fallback mode. Applying this permutation twice is not valid.
"""
import torch


def q_b_packet_permutation(device: torch.device) -> torch.Tensor:
    """Map a stored Q-B row to its index in MegaAttention's projected order."""
    columns = torch.arange(32768, device=device, dtype=torch.int64)
    return ((columns & ~255) | ((columns & 0x30) << 2) |
            ((columns & 6) << 3) | ((columns & 0xc0) >> 4) |
            ((columns & 8) >> 2) | (columns & 1))


def prepare_q_b_packet_weights(weight: torch.Tensor, scales: torch.Tensor):
    if weight.shape != (32768, 1280) or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Q_B weight must be FP8 E4M3FN[32768,1280] in projected row order")
    if scales.shape != (32768, 1) or scales.dtype != torch.float32:
        raise ValueError("Q_B weight scales must be float32[32768,1]")
    if weight.device != scales.device or not weight.is_contiguous() or not scales.is_contiguous():
        raise ValueError("Q_B weights and scales must be contiguous on one device")
    permutation = q_b_packet_permutation(weight.device)
    # Byte indexing does not require arithmetic support for the FP8 dtype.
    prepared = weight.view(torch.uint8).index_select(0, permutation).view(weight.dtype)
    return prepared, scales.index_select(0, permutation)
