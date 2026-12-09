"""Optional exact-order cancellation diagnostic, separate from Sail acceptance."""
import os
import pytest,torch,deep_gemm as dg
from test_segmented_k32_fused import pack
pytestmark = pytest.mark.skipif(
 os.getenv("DG_RUN_SEGMENTED_DIAGNOSTICS") != "1",
 reason="Exact K32 accumulation oracle is diagnostic, not the Sail FP8 acceptance contract")
@pytest.mark.parametrize('big',[32.,64.,128.,448.])
@pytest.mark.parametrize('small',[1.,.5,.0625])
def test_k32_strong_cancellation(big,small):
 m,n,k=17,128,512
 a=torch.zeros(m,k,dtype=torch.float8_e4m3fn);b=torch.zeros(n,k,dtype=a.dtype)
 a[:,:32]=big;b[:,:32]=big
 a[:,32:64]=small;b[:,32:64]=small
 a[:,64:96]=big;b[:,64:96]=-big
 storage=torch.full((m,2,384),float('nan'),device='cuda',dtype=a.dtype)
 x=storage[:,:,:256].copy_(a.cuda().view(m,2,256));w=b.cuda()
 sa=pack(torch.full((m,k//32),127,dtype=torch.uint8));sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
 out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
 dg.experimental.fp8_gemm_nt_segmented_k256_fused((x,sa),(w,sb),out,(39,32,64,128,16,32,3,(0,0,0)))
 # This diagnostic oracle accumulates K32 partials in FP32. At the largest magnitude
 # 0.125 is below an FP32 ULP, so the reference also legitimately returns 0.
 expected=torch.tensor(0.,dtype=torch.float32)
 for value in [32*big*big,32*small*small,-32*big*big]:expected+=value
 assert torch.all(out==expected.item()),(big,small,expected.item(),out[0,0].item())
