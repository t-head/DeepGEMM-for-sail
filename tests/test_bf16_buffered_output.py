"""General buffered BF16 overwrite, routing boundaries, and graph updates."""
import os
import ctypes
import tempfile
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import deep_gemm as dg


@pytest.fixture(autouse=True)
def full_m890(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('requires M890')
    p = torch.cuda.get_device_properties(0)
    if p.name != 'ZW-M890P' or p.multi_processor_count != 39:
        pytest.skip('qualified full 39-CU M890 required')
    old = dg.get_num_sms()
    dg.set_num_sms(39)
    monkeypatch.setenv('DG_BF16_ADAPTIVE', '1')
    matmul = torch.backends.cuda.matmul
    old_allow_tf32 = getattr(matmul, 'allow_tf32', None)
    if old_allow_tf32 is not None:
        matmul.allow_tf32 = False
    try:
        yield
    finally:
        if old_allow_tf32 is not None:
            matmul.allow_tf32 = old_allow_tf32
        dg.set_num_sms(old)


def inputs(n, k, offset=64, m=27280):
    torch.manual_seed(390)
    a = torch.randn(m*k+offset, device='cuda', dtype=torch.bfloat16)[offset:].view(m,k)
    b = torch.randn(n*k+offset, device='cuda', dtype=torch.bfloat16)[offset:].view(n,k)
    return a,b


def output(n, dtype=torch.bfloat16, offset=64, m=27280):
    storage = torch.full((m*n+offset+64,), -123, device='cuda', dtype=dtype)
    return storage, storage[offset:offset+m*n].view(m,n)


def check(a, b, d, storage, offset=64):
    assert torch.isfinite(d).all().item(), 'partial/no-op overwrite'
    assert (storage[:offset] == -123).all().item()
    assert (storage[offset+d.numel():] == -123).all().item()
    bf = b.float()
    numerator = torch.zeros((), device='cuda', dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    for lo in range(0,a.shape[0],256):
        expected = (a[lo:lo+256].float() @ bf.T).to(d.dtype).float()
        numerator += (d[lo:lo+256].float()-expected).square().sum(dtype=torch.float64)
        denominator += expected.square().sum(dtype=torch.float64)
    assert (numerator/denominator).sqrt().item() < (1e-4 if d.dtype == torch.float32 else .004)


def route(a,b,d,buffered,configs=None):
    # Some PPU profiler captures omit very short device events. Capture the
    # actual launcher's existing diagnostic instead of accepting an empty trace.
    dg.bf16_gemm_nt(a,b,d,configs=configs)
    d.fill_(float('nan'))
    libc = ctypes.CDLL(None)
    previous = os.environ.get('show_log')
    with tempfile.TemporaryFile() as log:
        libc.fflush(None)
        saved = os.dup(1)
        try:
            os.dup2(log.fileno(),1)
            os.environ['show_log']='1'
            dg.bf16_gemm_nt(a,b,d,configs=configs)
            torch.cuda.synchronize()
        finally:
            libc.fflush(None)
            os.dup2(saved,1)
            os.close(saved)
            if previous is None: os.environ.pop('show_log',None)
            else: os.environ['show_log']=previous
        log.seek(0)
        launched = log.read().decode()
    assert '[DenseGemm_BF16_' in launched, launched
    assert ('[DenseGemm_BF16_Buffered:]' in launched) == buffered, launched


def existing_output(a, b, d):
    # A restricted CU budget selects the existing kernel for the same inputs.
    old = dg.get_num_sms()
    dg.set_num_sms(38)
    try:
        dg.bf16_gemm_nt(a, b, d)
        return d.clone()
    finally:
        dg.set_num_sms(old)


@pytest.mark.parametrize("layout,m,k,n,bias,buffered,expected", [
    # Wave selection, including the short reduction and row-bias boundaries.
    ("nt", 80, 5120, 13824, True, False, "overlap_on:1"),
    ("nt", 256, 5120, 5120, True, False, "ThreadblockShape[256, 160, 64]"),
    ("nt", 257, 5120, 5120, True, False, "ThreadblockShape[288, 160, 64]"),
    ("nt", 321, 7168, 5376, False, False, "ThreadblockShape[384, 144, 64]"),
    ("nt", 384, 5120, 5120, True, False, "ThreadblockShape[384, 144, 64]"),
    ("nt", 384, 5120, 13824, True, False, "ThreadblockShape[384, 192, 64]"),
    ("nt", 769, 5376, 7168, False, False, "ThreadblockShape[256, 256, 64]"),
    ("nt", 960, 5376, 7168, False, False, "ThreadblockShape[256, 256, 64]"),
    ("nt", 34, 14336, 5376, False, False, "WarpShape[32, 48, 128]"),
    ("nt", 4208, 14336, 5376, False, False, "ThreadblockShape[384, 192, 64]"),
    ("tn", 5120, 111, 5120, False, False, "overlap_on:0"),
    ("nn", 449, 28672, 5376, False, False, "ThreadblockShape[256, 288, 64]"),
    ("nn", 2433, 5376, 14336, False, True, "stages:3,"),
    ("nn", 3648, 5376, 14336, False, True, "stages:4,"),
    ("nn", 4095, 5376, 14336, False, True, "stages:3,"),
    ("nn", 8017, 5376, 14336, False, True, "stages:4,"),
    ("nn", 1025, 5120, 5120, False, False, "ThreadblockShape[160, 512, 64]"),
    ("tn", 5376, 128, 14336, False, False, "ThreadblockShape[256, 128, 64]"),
    ("tn", 5120, 129, 5120, False, False, "ThreadblockShape[128, 128, 32]"),
    ("tn", 5120, 257, 5120, False, False, "ThreadblockShape[128, 256, 64]"),
    ("tn", 13824, 577, 5120, False, True, "tn_short_carry:1"),
    ("tn", 13824, 1024, 5120, False, True, "tn_short_carry:0"),
    ("nt", 4098, 7168, 5376, False, False, "ThreadblockShape[320, 256, 64]"),
    ("nn", 4353, 7168, 5376, False, False, "ThreadblockShape[320, 256, 64]"),
    ("nt", 4097, 5120, 5120, True, False, "ThreadblockShape[320, 256, 64]"),
    ("nn", 4096, 5376, 7168, False, True, "stages:4,"),
    ("nn", 4161, 5376, 7168, False, True, "stages:3,"),
    # Full tiles, split final waves and partial output rows.
    ("tn", 5376, 4095, 7168, False, True, "tail_tile:64x128, split:4x2"),
    ("tn", 5376, 4096, 7168, False, True, "tail_tile:64x64, split:4x4"),
    ("tn", 5376, 73710, 7168, False, True, "tail_tile:64x64, split:4x4"),
    ("nt", 4096, 5376, 7168, False, True, "tail_tile:128x128, split:2x2"),
    ("nt", 2561, 5120, 5120, True, True, "tail_tile:128x256, split:2x1"),
    ("nn", 4225, 5376, 14336, False, True, "tail_tile:192x128, split:1x2"),
    ("nn", 4288, 5376, 14336, False, True, "tail_tile:192x128, split:1x2"),
    ("nn", 4424, 5376, 7168, False, True, "tail_split:0"),
    ("nn", 5184, 5376, 14336, False, True, "tail_tile:64x128, split:1x2"),
    ("nn", 5185, 5376, 14336, False, True, "tail_tile:128x128, split:1x2"),
    ("nt", 127, 14336, 5376, False, False, "ThreadblockShape[128, 144, 64]"),
    ("nt", 1281, 14336, 5376, False, True, "idle_row:1"),
    ("nn", 23297, 5120, 5120, False, True, "idle_row:1"),
    ("nt", 23424, 5120, 5120, True, True, "idle_row:1"),
])
def test_bf16_wave_dispatch(layout, m, k, n, bias, buffered, expected, monkeypatch, capfd):
    torch.manual_seed(401)
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.randn((k, m) if layout == "tn" else (m, k), **kwargs)
    b = torch.randn((n, k) if layout == "nt" else (k, n), **kwargs)
    d = torch.empty(m, n, **kwargs)
    op = getattr(dg, 'bf16_gemm_' + layout)
    c = torch.randn(1, n, **kwargs) if bias else None
    reference = torch.empty_like(d)
    dg.set_num_sms(38)
    op(a, b, reference, c=c)
    dg.set_num_sms(39)
    op(a, b, d, c=c)
    d.fill_(float('nan'))
    libc = ctypes.CDLL(None)
    libc.fflush(None)
    capfd.readouterr()
    monkeypatch.setenv('show_log', '1')
    op(a, b, d, c=c)
    torch.cuda.synchronize()
    libc.fflush(None)
    launched = capfd.readouterr().out
    assert '[DenseGemm_BF16_' in launched, launched
    assert expected in launched, launched
    assert ('[DenseGemm_BF16_Buffered:]' in launched) == buffered, launched
    assert torch.equal(d, reference)


# Exercise both scheduler parities, M-tail boundaries, partial N tiles and
# incomplete K rings at sizes eligible for automatic buffered dispatch.
GENERAL_SHAPES = (
    [(m, 1544, k)
     for m in (3328, 3329, 3391, 3392, 3393, 3455, 3456, 3457,
               3519, 3520, 3521, 3583, 3584, 3585, 3776, 3777)
     for k in (192, 320, 1024)] +
    [(4096, 1288, k) for k in (448, 512, 576, 640, 704, 768, 832, 896, 960, 1088)] +
    [(4096, 16384, 4096), (4097, 16384, 4096), (4097, 4352, 4096), (4737, 18688, 4608)] +
    [(27279, 3072, 1024), (27280, 3072, 1024), (27281, 3072, 1024),
     (4096, 7168, 1024), (27280, 14344, 3072), (27280, 3080, 14336)]
)


@pytest.mark.parametrize('m,n,k', GENERAL_SHAPES)
def test_buffered_general_shapes(m, n, k):
    a,b = inputs(n,k,m=m)
    storage,d = output(n,m=m)
    baseline = existing_output(a, b, d)
    route(a,b,d,True)
    assert torch.equal(d,baseline), f'changed accumulation/rounding: {(m,n,k)}'
    check(a,b,d,storage)


@pytest.mark.parametrize('m,n,k', [(4096,1281,192),(4096,1288,128),(4096,1288,200)])
def test_buffered_alignment_boundaries(m, n, k):
    a,b = inputs(n,k,m=m)
    storage,d = output(n,m=m)
    route(a,b,d,False)
    check(a,b,d,storage)


@pytest.mark.parametrize('m,n,k,buffered', [
    (129, 128, 256, False),
    (64, 7168, 8192, False),
    (4096, 7168, 16384, True),
    (1025, 256, 1024, False),
    (4096, 256, 1024, False),
    (1025, 512, 1024, False),
    (1025, 520, 1024, False),
    (2048, 640, 1024, False),
    (4096, 576, 2048, False),
    (4096, 384, 4096, False),
    (1025, 3072, 1024, False),
    (3328, 1528, 1024, False),
    (3328, 1536, 1024, True),
    (12288, 576, 2048, False),
    (12288, 760, 1024, False),
    (12288, 768, 1024, True),
])
def test_buffered_automatic_performance_boundaries(m,n,k,buffered):
    a,b = inputs(n,k,m=m)
    storage,d = output(n,m=m)
    baseline = existing_output(a, b, d) if buffered else None
    route(a,b,d,buffered)
    if baseline is not None:
        assert torch.equal(d,baseline)
    check(a,b,d,storage)


@pytest.mark.parametrize('n,k', [(14336,3072),(3072,14336)])
def test_buffered_overwrite_and_graph(n,k):
    a,b = inputs(n,k)
    storage,d = output(n)
    baseline = existing_output(a, b, d)
    route(a,b,d,True)
    assert torch.equal(d,baseline), 'changed BF16 accumulation/rounding'
    check(a,b,d,storage)
    # New content, nondefault stream, reused storage and a repeated graph.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dg.bf16_gemm_nt(a,b,d)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dg.bf16_gemm_nt(a,b,d)
    for _ in range(2):
        a.mul_(.5); b.add_(.25); d.fill_(float('nan'))
        graph.replay()
        check(a,b,d,storage)


@pytest.mark.parametrize('kind', ['fp32','unaligned_d','explicit','cu_limit','adaptive_off'])
def test_buffered_bypasses(kind,monkeypatch):
    a,b = inputs(3072,14336)
    offset = 1 if kind == 'unaligned_d' else 64
    dtype = torch.float32 if kind == 'fp32' else torch.bfloat16
    storage,d = output(3072,dtype,offset)
    configs = (39,256,256,64,64,64,4,(0,0,0)) if kind == 'explicit' else None
    if kind == 'cu_limit': dg.set_num_sms(38)
    if kind == 'adaptive_off': monkeypatch.setenv('DG_BF16_ADAPTIVE','0')
    route(a,b,d,False,configs)
    check(a,b,d,storage,offset)
    if dtype == torch.float32:
        assert not torch.equal(d,d.bfloat16().float()), 'FP32 output was rounded to BF16'


def test_buffered_lut_precedence(tmp_path):
    # The LUT is initialized once per process, so use a fresh worker with the
    # override present before its first call. Its smaller tile must take priority.
    (tmp_path/'ZW-M890P_bf16_densegemm.lut').write_text('27280 3072 14336 128 256 64 32 64 3\n')
    env = dict(os.environ,SAIL_DEEPGEMM_LUT_PATH=str(tmp_path))
    subprocess.run([sys.executable,str(Path(__file__).resolve()),'--lut-worker'],env=env,check=True)


def test_buffered_cache_order_independent(tmp_path):
    manifests=[]
    for order in ('normal_first','buffered_first'):
        cache=tmp_path/order
        env=dict(os.environ,DG_JIT_CACHE_DIR=str(cache))
        env.pop('SAIL_DEEPGEMM_LUT_PATH', None)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--cache-worker',order],
                       env=env,check=True)
        sources={x.parent.name:dict(sha256=hashlib.sha256(x.read_bytes()).hexdigest(),
                                   includes=x.read_text().splitlines()[0])
                 for x in (cache/'cache').glob('kernel.*/kernel.cu')}
        assert len(sources)==2, sources
        # A runtime caches its include hash once: the two different include
        # graphs must have independent hashes regardless of which call is first.
        assert len({x['includes'] for x in sources.values()})==2, sources
        manifests.append(sources)
    assert manifests[0]==manifests[1], 'JIT dependency keys depend on call order'


POLICY_ASSERTIONS = '''
using deep_gemm_bf16_common::buffered_output_plan;
static_assert(!buffered_output_plan<false, false, true>(23425, 5120, 5120, 4).idle_row);
constexpr auto packed = buffered_output_plan<true, false, false>(2049, 5120, 5120, 4);
static_assert(packed.pack_row && packed.split_tail() && packed.main_m == 2048);
constexpr auto strips = buffered_output_plan<false, true, false>(5120, 5120, 16385, 3);
static_assert(strips.group == 3 && strips.tail.bm == 192 && strips.split_tail());
using deep_gemm_bf16_common::wide_nt_pipeline;
static_assert(wide_nt_pipeline(4096, 16384, 4096));
static_assert(!wide_nt_pipeline(4097, 16384, 4096));
static_assert(!wide_nt_pipeline(4096 + 192, 16384, 4096));
static_assert(wide_nt_pipeline(4096 + 193, 16384, 4096));
static_assert(wide_nt_pipeline(4096 + 257, 16384, 4096));
static_assert(wide_nt_pipeline(38 * 256 + 1, 16384, 4096));
static_assert(wide_nt_pipeline(5377, 21504, 5376));
using deep_gemm_bf16_common::buffered_output_stages;
static_assert(buffered_output_stages(27280,14336,3072,39,39,true,true) == 3);
static_assert(buffered_output_stages(27280,3072,14336,39,39,true,true) == 4);
static_assert(buffered_output_stages(27280,14336,3072,38,39,true,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,40,true,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,39,false,true) == 0);
static_assert(buffered_output_stages(27280,14336,3072,39,39,true,false) == 0);
constexpr bool general_shapes_supported() {
    for (int m = 1; m <= 1025; m += 17)
        for (int n : {8, 256, 264, 3072, 14344})
            for (int k = 192; k <= 2048; k += 64)
                if (!buffered_output_stages(m,n,k,39,39,true,true)) return false;
    return true;
}
static_assert(general_shapes_supported());
static_assert(buffered_output_stages(0,256,192,39,39,true,true) == 0);
static_assert(buffered_output_stages(256,255,192,39,39,true,true) == 0);
static_assert(buffered_output_stages(256,256,128,39,39,true,true) == 0);
static_assert(buffered_output_stages(256,256,193,39,39,true,true) == 0);
using deep_gemm_bf16_common::buffered_output_automatic;
static_assert(buffered_output_automatic(27279,14344,3072));
static_assert(buffered_output_automatic(4096,7168,1024));
static_assert(!buffered_output_automatic(1025,256,1024));
static_assert(!buffered_output_automatic(4096,256,1024));
static_assert(!buffered_output_automatic(1025,512,1024));
static_assert(!buffered_output_automatic(1025,520,1024));
static_assert(!buffered_output_automatic(2048,640,1024));
static_assert(!buffered_output_automatic(4096,576,2048));
static_assert(!buffered_output_automatic(1025,3072,1024));
static_assert(!buffered_output_automatic(3328,1528,1024));
static_assert(buffered_output_automatic(3328,1536,1024));
static_assert(!buffered_output_automatic(12288,576,2048));
static_assert(!buffered_output_automatic(12288,760,1024));
static_assert(buffered_output_automatic(12288,768,1024));
static_assert(buffered_output_stages(1025,512,1024,39,39,true,true) == 4);
static_assert(!buffered_output_automatic(129,128,256));
static_assert(!buffered_output_automatic(64,7168,8192));
static_assert(!buffered_output_automatic(4096,7168,16384));
'''


def test_buffered_policy_compile_time_assertions(tmp_path):
    header = (Path(__file__).resolve().parents[1] /
              'csrc/jit_kernels/heuristics/ppu0015/bf16_buffered_output.hpp')
    source = tmp_path / 'bf16_buffered_policy.cpp'
    source.write_text(f'#include <initializer_list>\n#include "{header}"\n' + POLICY_ASSERTIONS)
    subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-pedantic', '-fsyntax-only',
                    str(source)], check=True)


if __name__ == '__main__':
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, 'allow_tf32'):
        matmul.allow_tf32 = False
    dg.set_num_sms(39)
    a,b = inputs(3072,14336)
    storage,d = output(3072)
    if sys.argv[1:] == ['--lut-worker']:
        route(a,b,d,False)
        check(a,b,d,storage)
    else:
        assert sys.argv[1] == '--cache-worker'
        budgets = (38, 39) if sys.argv[2] == 'normal_first' else (39, 38)
        for budget in budgets:
            dg.set_num_sms(budget)
            dg.bf16_gemm_nt(a,b,d)
        torch.cuda.synchronize()
