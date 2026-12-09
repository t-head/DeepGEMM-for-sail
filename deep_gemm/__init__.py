import os
import shutil
import subprocess
import torch

# SDK root: env PPU_SDK > env PPU_HOME > default, then the compiler on PATH.
PPU_HOME = os.environ.get('PPU_SDK') or os.environ.get('PPU_HOME') or '/usr/local/PPU_SDK'
if not os.path.isfile(os.path.join(PPU_HOME, 'bin', 'hgcc')):
    compiler = shutil.which('hgcc')
    if compiler:
        PPU_HOME = os.path.dirname(os.path.dirname(os.path.realpath(compiler)))

from . import deep_gemm_tuner
from . import _C

# Configs
from ._C import (
    use_deterministic_algorithms,
    set_num_sms,
    get_num_sms,
    set_tc_util,
    get_tc_util,
    set_ignore_compile_dims,
    set_block_size_multiple_of,
    set_pdl,
    get_pdl,
    set_compile_mode,
    get_compile_mode,
)

# Layout utilities
from ._C import (
    transform_sf_into_required_layout,
    get_mn_major_tma_aligned_tensor,
    get_col_major_tensor,
    get_mk_alignment_for_contiguous_layout,
)

# Fused GEMM and communication
from .gemm_comm import (
    GemmReduceScatterWorkspace,
    get_workspace_for_gemm_reduce_scatter,
    fp8_gemm_nt_reduce_scatter,
    bf16_gemm_nt_reduce_scatter,
)

# acblasLt GEMMs
from ._C import (
    acblaslt_gemm_nt, acblaslt_gemm_nn,
    acblaslt_gemm_tn, acblaslt_gemm_tt,
)

# DeepGEMM Kernels
from ._C import (
    # BF16 GEMMs
    bf16_gemm_nt,
    bf16_gemm_nn,
    bf16_gemm_tn,
    bf16_gemm_tt,
    gemm_fp32_fp32_fp32_nt,
    k_grouped_bf16_gemm_tn_contiguous,
    k_grouped_bf16_gemm_tn_nopad,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nt_masked,
    m_grouped_bf16_gemm_nt_nopad,
    m_grouped_bf16_gemm_nt_fused,
    # BF16 x FP32 GEMM
    bf16xfp32_gemm_nt,
    # INT8 GEMMs
    int8_gemm_nt,
    m_grouped_int8_gemm_nt_contiguous,
    m_grouped_int8_gemm_nt_masked,
    m_grouped_int8_gemm_nt_nopad,
    m_grouped_int8_gemm_nt_fused,
    # FP8 GEMMs
    fp8_gemm_nt,
    fp8_gemm_nn,
    fp8_gemm_tn,
    fp8_gemm_tt,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_masked,
    m_grouped_fp8_gemm_nt_nopad,
    m_grouped_fp8_gemm_nt_fused,
    # FP4 GEMMs
    fp4_gemm_nt,
    m_grouped_fp4_gemm_nt_masked,
    m_grouped_fp4_gemm_nt_nopad,
    m_grouped_fp4_gemm_nt_fused,
    # MoE kernels
    moe_align_block_size,
    # SiLU / SiTU activation with explicit output mode and optional quantization
    ActivationMode, QuantMode,
    activation_and_mul, activation_and_mul_masked,
    # Unified weight preprocessing
    preprocess_weights_and_scales,
    # deprecated scale-only alias of preprocess_weights_and_scales(MXFP4, False)
    preprocess_mxfp4_scales,
    # deprecated alias of preprocess_weights_and_scales(MXFP4, True)
    preprocess_mxfp4_weight_for_act_and_quant_fusing,
    PreprocessMode,
    # W4FA8 (mxfp4 weights, per-row FP8 activation)
    fp8_fp4_gemm_nt,
    m_grouped_gemm_fp8_fp4_bf16_nt_nopad,
    m_grouped_gemm_fp8_fp4_bf16_nt_masked,
    m_grouped_gemm_fp8_fp4_bf16_nt_fused,
    # W4A8 (NVFP4 weights, FP8 activation, BF16 output)
    gemm_fp8_nvfp4_bf16_nt,
    m_grouped_gemm_fp8_nvfp4_bf16_nt_nopad,
    m_grouped_gemm_fp8_nvfp4_bf16_nt_masked,
    m_grouped_gemm_fp8_nvfp4_bf16_nt_fused,
    # A8W4 INT8 GEMMs / device weight preprocessing
    m_grouped_gemm_int8_int4_bf16_nt_masked,
    m_grouped_gemm_int8_int4_bf16_nt_nopad,
    preprocess_a8w4_weight,
    # W4A16 / W4FA16 GEMMs
    m_grouped_gemm_w4a16_nopad,
    m_grouped_gemm_w4a16_masked,
    m_grouped_gemm_w4a16_fused,
    # Hyperconnection kernels
    tf32_hc_prenorm_gemm,
    mega_mhc,
    bf16_mega_gate,
    # Einsum kernels
    fp8_einsum,
    int8_einsum,
    # Attention kernels (MQA logits)
    get_mqa_logits_metadata,
    int8_mqa_logits,
    fp8_mqa_logits,
    fp8_fp4_mqa_logits,
    # Attention kernels (paged MQA logits)
    get_paged_mqa_logits_metadata,
    int8_paged_mqa_logits,
    fp8_paged_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    # Attention kernels (avg MQA logits)
    int8_mqa_avg_logits,
    int8_paged_mqa_avg_logits,
    fp8_fp4_mqa_avg_logits,
    fp8_mqa_avg_logits,
    fp8_paged_mqa_avg_logits,
    fp8_fp4_paged_mqa_avg_logits,
    # Attention kernels (sparse MQA logits)
    get_sparse_mqa_logits_metadata,
    fp8_fp4_sparse_mqa_logits,
    int8_sparse_mqa_logits,
    get_paged_sparse_mqa_logits_metadata,
    fp8_fp4_paged_sparse_mqa_logits,
    int8_paged_sparse_mqa_logits,
)

from ._C import epilogue, experimental

_C.init(
    os.path.dirname(os.path.abspath(__file__)), # Library root directory path
    PPU_HOME         # SDK root
)


# Unimplemented kernels are instead routed to a unified `unimplemented` function below.
# from ._C import (
#     # K-Grouped
#     k_grouped_fp8_gemm_nt_contiguous,
#     k_grouped_fp8_gemm_tn_contiguous,

#     # a8w4 M-Grouped NN
#     m_grouped_fp8_fp4_gemm_nn_contiguous,

#     # M-grouped NN
#     m_grouped_fp8_gemm_nn_contiguous,
#     m_grouped_bf16_gemm_nn_contiguous,
# )

def unimplemented(*args, **kwargs):
    raise NotImplementedError(
        'This kernel is not yet ported to DeepGEMM (PPU build)')

# API names for kernels not yet ported to the PPU build -> unimplemented
k_grouped_fp8_gemm_nt_contiguous = unimplemented
k_grouped_fp8_gemm_tn_contiguous = unimplemented
m_grouped_fp8_gemm_nn_contiguous = unimplemented
fp8_gemm_nt_skip_head_mid = unimplemented

# Backward-compatible aliases
get_col_major_tma_aligned_tensor = get_mn_major_tma_aligned_tensor
get_m_alignment_for_contiguous_layout = get_mk_alignment_for_contiguous_layout

# ---------------------------------------------------------------------------
# Compatibility aliases for legacy APIs
# ---------------------------------------------------------------------------

# --- BF16 dense GEMM ---
gemm_bf16_bf16_bf16_nt = bf16_gemm_nt
gemm_bf16_bf16_fp32_nt = bf16_gemm_nt
gemm_bf16_bf16_bf16_nn = bf16_gemm_nn
gemm_bf16_bf16_bf16_tn = bf16_gemm_tn
gemm_bf16_bf16_bf16_tt = bf16_gemm_tt

# --- BF16 x FP32 dense GEMM (FP32 weight split into two BF16 parts) ---
def gemm_bf16xfp32(x, w_high, w_low, scale, use_fp32_output=False):
    """BF16 x FP32 GEMM convenience wrapper for the native NT API."""
    return bf16xfp32_gemm_nt(x, w_high, w_low, scale, use_fp32_output)

# --- BF16 M-grouped GEMM ---
m_grouped_gemm_bf16_bf16_bf16_nt_contiguous = m_grouped_bf16_gemm_nt_contiguous
m_grouped_gemm_bf16_bf16_bf16_nt_masked = m_grouped_bf16_gemm_nt_masked
m_grouped_gemm_bf16_bf16_bf16_nt_nopad = m_grouped_bf16_gemm_nt_nopad
m_grouped_gemm_bf16_bf16_bf16_nt_fused = m_grouped_bf16_gemm_nt_fused

# --- INT8 dense GEMM ---
gemm_int8_int8_bf16_nt = int8_gemm_nt

# --- INT8 M-grouped GEMM ---
m_grouped_gemm_int8_int8_bf16_nt_contiguous = m_grouped_int8_gemm_nt_contiguous
m_grouped_gemm_int8_int8_bf16_nt_masked = m_grouped_int8_gemm_nt_masked
m_grouped_gemm_int8_int8_bf16_nt_nopad = m_grouped_int8_gemm_nt_nopad
m_grouped_gemm_int8_int8_bf16_nt_fused = m_grouped_int8_gemm_nt_fused

# --- FP8 dense GEMM ---
# The latest APIs return FP32 for results
gemm_fp8_fp8_bf16_nt = fp8_gemm_nt
gemm_fp8_fp8_bf16_nn = fp8_gemm_nn
gemm_fp8_fp8_bf16_tn = fp8_gemm_tn
gemm_fp8_fp8_bf16_tt = fp8_gemm_tt

# --- FP8 M-grouped GEMM
m_grouped_gemm_fp8_fp8_bf16_nt_contiguous = m_grouped_fp8_gemm_nt_contiguous
m_grouped_gemm_fp8_fp8_bf16_nt_masked = m_grouped_fp8_gemm_nt_masked
m_grouped_gemm_fp8_fp8_bf16_nt_nopad = m_grouped_fp8_gemm_nt_nopad
m_grouped_gemm_fp8_fp8_bf16_nt_fused = m_grouped_fp8_gemm_nt_fused

fp8_m_grouped_gemm_nt_masked = m_grouped_fp8_gemm_nt_masked

# --- FP4 dense GEMM ---
gemm_fp4_fp4_bf16_nt = fp4_gemm_nt

# --- FP4 M-grouped GEMM
m_grouped_gemm_fp4_fp4_bf16_nt_masked = m_grouped_fp4_gemm_nt_masked
m_grouped_gemm_fp4_fp4_bf16_nt_nopad = m_grouped_fp4_gemm_nt_nopad
m_grouped_gemm_fp4_fp4_bf16_nt_fused = m_grouped_fp4_gemm_nt_fused

# --- FP8 FP4 dense GEMM ---
gemm_fp8_fp4_bf16_nt = fp8_fp4_gemm_nt

def _transpose_raw_pair(pair):
    """Transposes the raw operand and its associated scale matrix.

    Args:
        pair: Two-dimensional (quantized values, scales) pair.

    Returns:
        A (values, scales) pair with both two-dimensional views transposed.
    """
    values, scales = pair
    return values.T, scales.T


def fp8_fp4_gemm_nn(a, b, d, c=None, **kwargs):
    """Writes the scaled product A @ B plus optional C into D.

    Args:
        a: Left (values, scales) pair in untransposed orientation.
        b: Right (values, scales) pair in untransposed orientation.
        d: Preallocated output matrix [M, N], overwritten in place.
        c: Optional full [M, N] addend or [1, N] bias under the NT scale rules.
            Pass d for in-place accumulation. Use fp4_gemm_nt for FP4 × FP4 bias.
        **kwargs: Keyword arguments forwarded to fp8_fp4_gemm_nt, including scale
            recipes.
    """
    return fp8_fp4_gemm_nt(a, _transpose_raw_pair(b), d, c=c, **kwargs)


def fp8_fp4_gemm_tn(a, b, d, c=None, **kwargs):
    """Writes the scaled product A.T @ B plus optional C into D.

    Args:
        a: Left (values, scales) pair in transposed orientation.
        b: Right (values, scales) pair in untransposed orientation.
        d: Preallocated output matrix [M, N], overwritten in place.
        c: Optional full [M, N] addend or [1, N] bias under the NT scale rules.
            Pass d for in-place accumulation. Use fp4_gemm_nt for FP4 × FP4 bias.
        **kwargs: Keyword arguments forwarded to fp8_fp4_gemm_nt, including scale
            recipes.
    """
    return fp8_fp4_gemm_nt(_transpose_raw_pair(a), _transpose_raw_pair(b), d, c=c, **kwargs)


def fp8_fp4_gemm_tt(a, b, d, c=None, **kwargs):
    """Writes the scaled product A.T @ B.T plus optional C into D.

    Args:
        a: Left (values, scales) pair in transposed orientation.
        b: Right (values, scales) pair in transposed orientation.
        d: Preallocated output matrix [M, N], overwritten in place.
        c: Optional full [M, N] addend or [1, N] bias under the NT scale rules.
            Pass d for in-place accumulation. Use fp4_gemm_nt for FP4 × FP4 bias.
        **kwargs: Keyword arguments forwarded to fp8_fp4_gemm_nt, including scale
            recipes.
    """
    return fp8_fp4_gemm_nt(_transpose_raw_pair(a), b, d, c=c, **kwargs)

# --- FP8 FP4 M-grouped GEMM ---
m_grouped_fp8_fp4_gemm_nt_contiguous = unimplemented
m_grouped_fp8_fp4_gemm_nn_contiguous = unimplemented
m_grouped_fp8_fp4_gemm_nt_masked = unimplemented

# Mega kernels
from .mega import (
    SymmBuffer,
    int8_int8_mega_moe,
    get_symm_buffer_for_mega_moe,
    transform_weights_for_mega_moe,
    fp4_fp4_mega_moe,
    mega_moe_pre_dispatch,
    transform_weights_for_fp8_mega_moe, transform_weights_for_w4a16_mega_moe,
    fp8_fp8_mega_moe, bf16_fp4_mega_moe,
    transform_weights_for_w4a8_mega_moe, fp8_fp4_mega_moe,
)

# Some utils
from . import testing
from . import utils
from .utils import *
from .testing import bench_kineto, calc_diff

# Legacy Triton kernels
try:
    from . import legacy
except Exception as e:
    print(f'Failed to load legacy DeepGEMM Triton kernels: {e}')
