"""Invocation-local metadata flags must be refreshed in both directions on replay."""
import pytest
import torch
import deep_gemm as dg

def pack(exp):
 words=exp.contiguous().view(torch.int32)
 out=torch.empty_strided(words.shape,(1,(words.size(0)+3)//4*4),device="cuda",dtype=torch.int32)
 return out.copy_(words)

@pytest.mark.parametrize('config',[
 (39,32,64,128,16,32,3,(0,0,0)),
 (39,64,128,128,32,32,3,(0,0,0)),
 (39,48,128,128,16,32,3,(0,0,0)),
 (39,96,64,128,16,16,3,(0,0,0)),
])
@pytest.mark.parametrize('k',[256,2304])
def test_flags_recomputed_across_safe_nan_safe(config,k):
 m,n=65,256
 a=torch.ones(m,k//256,384,device='cuda',dtype=torch.float8_e4m3fn)[:,:,:256]
 b=torch.ones(n,k,device='cuda',dtype=a.dtype)
 sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
 sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
 out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
 call=lambda:dg.experimental.fp8_gemm_nt_segmented_k256_fused((a,sa),(b,sb),out,config)
 call();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):call()
 for operand,axis,index in [(sa,0,32),(sb,1,33),(sa,0,m-1)]:
  operand[index,-1]=-1  # Four UE8M0 NaNs, in the last K2048 metadata region.
  g.replay()
  expected_nan=torch.zeros(m,n,dtype=torch.bool,device='cuda')
  if axis==0:expected_nan[index,:]=True
  else:expected_nan[:,index]=True
  assert torch.equal(torch.isnan(out),expected_nan)
  assert torch.all(out[~expected_nan]==k)
  operand[index,-1]=0x7f7f7f7f
  g.replay()
  assert torch.all(out==k)


@pytest.mark.parametrize('config',[(39,32,64,128,16,32,3,(0,0,0)),(39,64,128,128,32,32,3,(0,0,0))])
def test_common_b_predicate_recomputed(config):
 m,n,k=65,256,2304
 a=torch.ones(m,k//256,384,device='cuda',dtype=torch.float8_e4m3fn)[:,:,:256]
 b=torch.ones(n,k,device='cuda',dtype=a.dtype)
 sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
 sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
 out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
 call=lambda:dg.experimental.fp8_gemm_nt_segmented_k256_fused((a,sa),(b,sb),out,config)
 call();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):call()
 # All exponents remain safe, but one B row differs from its N32 neighbours.
 sb[33,-1]=0x80808080-2**32
 g.replay();expected=torch.full_like(out,k);expected[:,33]+=128
 assert torch.equal(out,expected)

 sb[33,-1]=0x7f7f7f7f;g.replay();assert torch.all(out==k)
 # Every B row in one N32 block now shares a new power; fast mode may re-enable.
 sb[32:64,-1]=0x80808080-2**32
 g.replay();expected.fill_(k);expected[:,32:64]+=128
 assert torch.equal(out,expected)


def test_runtime_cache_keeps_scale_reuse_domains_separate():
 # M is absent from the original shape-specialization key. Alternate shapes
 # with the same N/K/tile but different resource admission, then replay all
 # three in one graph. Reusing the wrong kernel would read missing flag words.
 n,k=4096,1024
 b=torch.ones(n,k,device='cuda',dtype=torch.float8_e4m3fn)
 sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
 config=(39,32,64,128,16,32,3,(0,0,0))
 operands=[]
 for m in [31,65,31]:
  a=torch.ones(m,k//256,384,device='cuda',dtype=b.dtype)[:,:,:256]
  sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
  out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
  operands.append((a,sa,out))
 def calls():
  for a,sa,out in operands:
   dg.experimental.fp8_gemm_nt_segmented_k256_fused((a,sa),(b,sb),out,config)
 calls();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):calls()
 sb[32:64,-1]=0x80808080-2**32
 for _ in range(3):
  g.replay()
  for _,_,out in operands:
   expected=torch.full_like(out,k);expected[:,32:64]+=128
   assert torch.equal(out,expected)
