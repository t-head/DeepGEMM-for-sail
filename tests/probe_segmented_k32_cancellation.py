"""Compare original, native K32 and independent framework dot behavior."""
import json,torch
import deep_gemm as dg
def pack(exp):
    words=exp.contiguous().view(torch.int32)
    out=torch.empty_strided(words.shape,(1,(words.size(0)+3)//4*4),device="cuda",dtype=torch.int32)
    return out.copy_(words)


torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
m,n,k=17,128,256
cfg=(39,32,64,128,16,32,3,(0,0,0))
sa=pack(torch.full((m,k//32),127,dtype=torch.uint8))
sb=pack(torch.full((n,k//32),127,dtype=torch.uint8))
out=torch.empty(m,n,device='cuda',dtype=torch.bfloat16)
for split in [1,2,4,8,16,24,31]:
 for big in [32.,64.,128.]:
  for small in [1.,.25,.125,.0625]:
   a=torch.zeros(m,k);b=torch.zeros(n,k)
   a[:,:split]=big;b[:,:split]=big
   a[:,split:32]=small;b[:,split:32]=small
   a[:,32:32+split]=big;b[:,32:32+split]=-big
   first=torch.tensor(split*big*big+(32-split)*small*small,dtype=torch.float32)
   expected=float((first-torch.tensor(split*big*big,dtype=torch.float32)).bfloat16())
   x=torch.full((m,1,384),float('nan'),device='cuda',dtype=torch.float8_e4m3fn)
   seg=x[:,:,:256].copy_(a.cuda().to(torch.float8_e4m3fn).view(m,1,256))
   w=b.cuda().to(torch.float8_e4m3fn)
   vals={}
   for name,fn in [('native',lambda:dg.experimental.fp8_gemm_nt_segmented_k256_fused((seg,sa),(w,sb),out,cfg)),
                   ('ordinary',lambda:dg.experimental.fp8_gemm_nt_segmented_k256((seg,sa),(w,sb),out))]:
    fn();vals[name]=float(out[0,0]);assert torch.all(out==out[0,0])
   ac,bc=a.cuda(),b.cuda()
   vals['framework_fp32']=float((ac@bc.T).bfloat16()[0,0])
   vals['framework_bf16']=float((ac.bfloat16()@bc.bfloat16().T)[0,0])
   print(json.dumps(dict(split=split,big=big,small=small,expected_k32_fp32=expected,actual=vals,
                        exact={name:value==expected for name,value in vals.items()})),flush=True)
