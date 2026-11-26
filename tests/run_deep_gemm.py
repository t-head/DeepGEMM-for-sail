from contextlib import ExitStack
import os
import gc
import sys
import torch
import random
import deep_gemm
from utils import parse_deepgemm_string_re, read_cmds_from_file, get_arch_version
from utils import test_gemm, test_m_grouped_gemm_contiguous, test_m_grouped_gemm_masked, test_m_grouped_gemm_nopad, test_m_grouped_gemm_fused
from utils import test_k_grouped_gemm_contiguous, test_k_grouped_gemm_nopad
from utils import test_hc_prenorm_gemm, test_mqa_logits, test_paged_mqa_logits, test_sparse_mqa_logits, test_mega_mhc, test_mega_gate, test_mega_hc
from utils import test_batch_gemm
from utils import get_acc_check, get_benchmark, set_acc_check, set_benchmark
from utils import judge_device_type, set_ref_backend
import atexit

def device_version_supported(one_case):
    """Per-case device version gate.

    Returns (supported, reason). Cases that rely on hardware capabilities
    absent on the current device are skipped instead of failing, so the same
    caselist can run on both PPU1.0 and PPU1.5.
    """
    data_type = one_case.get('data_type')
    gemm_type = one_case.get('gemm_type')
    if (gemm_type in ('DenseGemm', 'Normal') and one_case.get('layout') in ('nn', 'tn', 'tt')
            and get_arch_version() != 89):
        return False, 'Transposed BF16 dense layouts require M890'
    if gemm_type in ('V41fQkvLora', 'V41fWvOProj', 'MegaHC', 'DenseFused', 'AllGatherGemm') and get_arch_version() != 89:
        return False, f'{gemm_type} requires M890'
    if data_type == 'bf16xfp32' and get_arch_version() not in (80, 89):
        return False, 'BF16xFP32 requires a supported PPU architecture'
    if (one_case.get('gemm_type') in ('MqaLogits', 'PagedMqaLogits', 'MqaAvgLogits', 'PagedMqaAvgLogits')
            and data_type == torch.int8 and get_arch_version() != 80):
        return False, 'INT8 indexer requires 810E'
    sparse_int8 = (one_case.get('gemm_type') in ('SparseMqaLogits', 'PagedSparseMqaLogits')
                   and data_type == torch.int8)
    if sparse_int8 and get_arch_version() != 80:
        return False, 'INT8 sparse MQA logits requires PPU1.0 (ZW810E)'
    # Some M890P SDKs report ZW-Unknown; use the architecture, as in the kernel dispatch.
    if one_case.get('device') == 'm890p' and get_arch_version() != 89:
        return False, 'This regression case requires M890P'
    if one_case.get('device') == '810e' and 'ZW810E' not in torch.cuda.get_device_name():
        return False, 'This regression case requires ZW810E'
    if gemm_type == 'Activation':
        arch = get_arch_version()
        if arch not in (80, 89):
            return False, 'Activation requires PPU1.0 or PPU1.5'
        if arch == 80 and one_case.get('quant_mode') not in ('BF16', 'INT8_CHANNEL'):
            return False, 'PPU1.0 activation supports only BF16 and INT8_CHANNEL'
    if data_type in ('w4fa16_mma', 'w4fa8_mma', 'w4a8_nvfp4'):
        if get_arch_version() < 89:
            return False, 'W4 MMA requires PPU1.5 or later'
    if gemm_type in ('KGroupedContiguous', 'KGroupedNopad'):
        if get_arch_version() != 89 or 'M890' not in torch.cuda.get_device_name():
            return False, f'{gemm_type} currently requires Zhenwu M890P'
    if (one_case.get('gemm_type') == 'GroupedContiguous'
            and one_case.get('bf16_regression') in ('accumulation', 'layout')
            and get_arch_version() != 89):
        return False, 'Grouped BF16 regression requires PPU1.5'
    if one_case.get('gemm_type') == 'MegaMhc':
        arch = get_arch_version()
        if arch not in (80, 89):
            return False, 'Mega-mHC requires 810E or M890'
        if data_type == torch.float8_e4m3fn and arch != 89:
            return False, 'Mega-mHC FP8 output requires M890'
        if data_type == torch.int8 and arch != 80:
            return False, 'Mega-mHC INT8 output requires 810E'
        return True, ''
    # fp4 (mxfp4, ue8m0 scale) GEMM/attention kernels require PPU1.5 or later,
    # see the PPU0015 ArchTag in csrc/jit_kernels/impls/ppu0015/fp4_gemm.hpp
    if data_type == torch.uint8 and get_arch_version() < 89:
        return False, "fp4(mxfp4) requires PPU1.5 (ZW890) or later"
    # fp8 GEMM kernels hang on PPU1.0 (ZW810E), require PPU1.5 or later
    if data_type == torch.float8_e4m3fn and get_arch_version() < 89:
        return False, "fp8 requires PPU1.5 (ZW890) or later"
    return True, ""
def device_sync_at_exit():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        print("Device synchronized on exit.")
atexit.register(device_sync_at_exit)


def run_attention_regression(args):
    from test_attention import test_ks_ke, test_per_layer_cache_view, test_unscaled_fp8_paged_avg
    functions = {
        'ks_ke': test_ks_ke,
        'cache_view': test_per_layer_cache_view,
        'unscaled_fp8_paged_avg': test_unscaled_fp8_paged_avg,
    }
    return functions[args['case']](check_accuracy=get_acc_check())


def run_preprocessing_regression(args):
    from test_fp4_core import test_mxfp4_preprocessing
    return test_mxfp4_preprocessing(check_accuracy=get_acc_check())


def run_activation_regression(args):
    from test_activation import test_checkin_activation
    return test_checkin_activation(args, check_accuracy=get_acc_check())


def run_moe_align(args):
    if args.get('case') != 'invalid_routes':
        raise ValueError(f"Unsupported MoE align regression: {args.get('case')}")
    from test_moe_align_invalid_routes import main
    return main(check_accuracy=get_acc_check())


def run_v41f_qkv_lora(args):
    from test_v41f_qkv_lora import replay_v41f_qkv_lora
    return replay_v41f_qkv_lora(args, check_accuracy=get_acc_check(), benchmark=get_benchmark())


def run_v41f_wv_o_proj(args):
    from test_v41f_wv_o_proj import run_checkin
    return run_checkin(args, check_accuracy=get_acc_check(), benchmark=get_benchmark())


def run_gemm_reduce_scatter(args):
    from test_gemm_comm import replay_case
    return replay_case(args, check_accuracy=get_acc_check())


def run_all_gather_gemm(args):
    from test_all_gather_gemm import replay_case
    return replay_case(args, check_accuracy=get_acc_check())


def run_mega_moe(args):
    if os.environ.get("HGGC_WARM_UP") or not get_acc_check() or get_benchmark():
        raise ValueError("MegaMoE format replay runs complete correctness checks; "
                         "use tests/bench_mega_moe.py for timing")
    from test_mega_moe_precisions import replay_nvfp4_mega_moe
    return replay_nvfp4_mega_moe(args)


def call_test_func(gemm_type, func_args):
    if gemm_type == "DenseFused":
        from dense_gemm_case import run_checkin
        return run_checkin(func_args)
    supported_call_funcs = {
        "KGroupedContiguous": test_k_grouped_gemm_contiguous,
        "KGroupedNopad": test_k_grouped_gemm_nopad,
        "GroupedContiguous": test_m_grouped_gemm_contiguous,
        "GroupedNoPad": test_m_grouped_gemm_nopad,
        "GroupedFused" : test_m_grouped_gemm_fused,
        "GroupedMasked": test_m_grouped_gemm_masked,
        "DenseGemm": test_gemm,
        "HcPrenormGemm": test_hc_prenorm_gemm,
        "Normal": test_gemm,
        "MqaLogits": test_mqa_logits,
        "PagedMqaLogits": test_paged_mqa_logits,
        # Avg variants reuse the same test functions, which branch on gemm_type
        "MqaAvgLogits": test_mqa_logits,
        "PagedMqaAvgLogits": test_paged_mqa_logits,
        # Sparse MQA logits (both flavors share the test function, which branches on gemm_type)
        "SparseMqaLogits": test_sparse_mqa_logits,
        "PagedSparseMqaLogits": test_sparse_mqa_logits,
        "MegaMhc": test_mega_mhc,
        "MegaHC": test_mega_hc,
        "BatchGemm": test_batch_gemm,
        "AttentionRegression": run_attention_regression,
        "Preprocess": run_preprocessing_regression,
        "Activation": run_activation_regression,
        "MoeAlign": run_moe_align,
        "MegaGate": test_mega_gate,
        "V41fQkvLora": run_v41f_qkv_lora,
        "V41fWvOProj": run_v41f_wv_o_proj,
        "GemmReduceScatter": run_gemm_reduce_scatter,
        "AllGatherGemm": run_all_gather_gemm,
        "MegaMoE": run_mega_moe,
    }

    if gemm_type in supported_call_funcs.keys():
        test_func = supported_call_funcs[gemm_type]
        judge_device_type()
        return test_func(func_args)
    else:
        raise ValueError(f"Unsupported test function: {gemm_type}")

if __name__ == '__main__':
    if 'LOCAL_RANK' in os.environ:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    import argparse

    parser = argparse.ArgumentParser(description="Process some files.")
    parser.add_argument('--format',  type=str, default=None, help="Case cmd to describe problem size.")
    parser.add_argument('--caselist', default=None, type=str, required=False, help='the folder of DG cases')
    parser.add_argument('--case_idx', default=None, type=int, required=False, help='the line index(1~line) of case in caselist file')
    parser.add_argument("--require_supported", action="store_true", help="Fail if a case is unsupported on this device")
    parser.add_argument("--disable_acc", action="store_true", help="if or not open accuracy check")
    parser.add_argument('--benchmark', default=False, action="store_true", required=False, help='specify if run benchmark')
    parser.add_argument('--ref_backend', default="device", type=str, required=False, choices=["host", "device"], help='specify the backend used to compute ref output')

    args = parser.parse_args()
    warm_up = bool(os.environ.get("HGGC_WARM_UP"))
    set_benchmark(args.benchmark and not warm_up)
    set_ref_backend(args.ref_backend)
    if args.disable_acc or warm_up:
        set_acc_check(0)
    dg_cases = list()
    if args.format:
        one_case = parse_deepgemm_string_re(args.format)
        dg_cases.append(one_case)
    elif args.caselist:
        dg_cases = read_cmds_from_file(os.path.abspath(args.caselist))
        if len(dg_cases) == 0:
            print("no dg_cases found")
            exit(-1)
        if args.case_idx is not None:
            if not 1 <= args.case_idx <= len(dg_cases):
                print(f"ERROR: --case_idx must be between 1 and {len(dg_cases)}")
                sys.exit(2)
            dg_cases = [dg_cases[args.case_idx-1]]
    else:
        print("ERROR: must give --caselist or --format")
        exit(1)
    total = len(dg_cases)
    failures = []
    skipped = []
    # Reinitializing the communicator between records can leave ranks on different rendezvous IDs.
    share_moe_group = (get_acc_check() and not get_benchmark() and int(os.getenv('WORLD_SIZE', '1')) > 1
                       and sum(case['gemm_type'] == 'MegaMoE' for case in dg_cases) > 1)
    with ExitStack() as stack:
        for idx, one_case in enumerate(dg_cases):
            print(f'Profiling {idx + 1}/{total}')
            print(f'case info:{one_case}')
            supported, reason = device_version_supported(one_case)
            if not supported:
                skipped.append((idx + 1, reason))
                if args.require_supported:
                    failures.append((idx + 1, reason))
                print(f"> Skipped (device version gate): {reason}\n", flush=True)
                continue
            shared_moe = share_moe_group and one_case['gemm_type'] == 'MegaMoE'
            try:
                if shared_moe and not torch.distributed.is_initialized():
                    from test_mega_moe import _distributed_group
                    stack.enter_context(_distributed_group())
                call_test_func(one_case['gemm_type'], one_case)
            except (Exception, SystemExit) as e:
                if shared_moe:
                    # Let torchrun stop peers instead of entering the next collective on one rank.
                    raise
                failures.append((idx + 1, str(e)))
                print(f"❌ Test {idx + 1} failed with error: {e}")
                del e  # release traceback-held tensors immediately
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    executed = total - len(skipped)
    print(f"Summary: total={total}, executed={executed}, skipped={len(skipped)}, failures={len(failures)}, warm_up={warm_up}")
    sys.exit(1 if failures or executed == 0 else 0)
