"""CPU builds and signs projections, GPU generates candidates, exact CPU verifier."""
from prep import *
from residual import solve
import ctypes as ct
from collections import defaultdict
from functools import lru_cache
from time import perf_counter as now
@lru_cache(maxsize=4096)
def exact(i,key):
    return Exact(raw(records[i][key]))
def verify(arg):
    j,pairs=arg
    t=now()
    if not pairs:return j,[],{},0
    z={f:exact(0,f) for f,a,b in pairs}
    ans,_,c=solve(z,exact(1,j),pairs)
    return j,ans,c,now()-t
def split(tag):
    d=rows('output/'+tag+'.csv')
    return [[r for r in d if int(r['side'])==i] for i in (0,1)]
def dev(a):
    return torch.from_numpy(a).cuda()
def sync():torch.cuda.synchronize();return now()
def addr(*ar):return [ct.c_void_p(v.data_ptr()) for v in ar]
def transfer(obj):
    res={k:dev(v) for k,v in obj.items() if k!='spans'}
    for e in '01':
        res['h'+e]=res['c'+e].half()
        res['t'+e]=res['c'+e]
    return res
def gpu(x,y,e,sel,precision,lib):
    stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    ns=len(x['meta'])
    ids=dev(sel);c=y['h'+e][ids[:,0].long()].contiguous()
    a=x['h'+e]
    if precision=='bit':a=torch.nn.functional.pad(a,(0,0,0,(-len(a))%16))
    if precision=='f32':a=a.float();c=c.float()
    cap=4000000;limit=4000000
    out=torch.empty((cap,4),dtype=torch.int32,device='cuda')
    cnt=torch.zeros(2,dtype=torch.int64,device='cuda')
    dst=torch.empty((limit,4),dtype=torch.int32,device='cuda')
    fin=torch.zeros(1,dtype=torch.int64,device='cuda')
    blocks=min(4096,max(8,320000000//ns))
    t=sync()
    for i in range(0,len(sel),blocks):
        b=c[i:i+blocks]
        if precision=='bit':
            z=torch.empty((len(b),(ns+15)//16),dtype=torch.int16,device='cuda')
            buf=torch.nn.functional.pad(b,(0,0,0,(-len(b))%16))
            rc=lib.bit(ns,i,len(b),*addr(buf,a,z,x['meta'],y['meta'],x['t'+e],y['c'+e],y['l'+e],ids,cnt,out),cap,stream)
            assert not rc,rc
            del z
            continue
        z=torch.mm(b,a.T,out_dtype=torch.float32) if precision=='half' else torch.mm(b,a.T)
        rc=lib.run(ns,i,len(b),*addr(z,x['meta'],y['meta'],x['t'+e],y['c'+e],y['l'+e],ids,cnt,out),cap,stream)
        assert not rc,rc
        del z
    first,post=cnt.cpu().tolist()
    assert post<=cap and ns*len(sel)<2**63,(first,post,ns)
    u=sync()
    if post:
        rc=lib.check(post,*addr(out,cnt),cap,*addr(x['w'+e],y['w'+e],x['s'+e],y['s'+e],x['meta'],y['meta'],dst,fin),limit,stream)
        assert not rc,rc
    count=fin.item();assert count<=limit
    data=dst[:count].cpu().numpy()
    return data,dict(packets=len(sel),cells=len(sel)*ns,pre=first,post=post,probes=count,scan=u-t,refine=sync()-u)
def witness():
    rng=np.random.default_rng(484)
    u=rng.integers(0,256,size=(1024,80),dtype='i4');v=u[::-1].copy()
    u[:32,:]=0;u[:32,0]=2048;v[:32]=u[:32]
    ref=u@v.T
    got=torch.mm(dev(u).half(),dev(v).half().T,out_dtype=torch.float32).cpu().numpy()
    assert (ref==got).all()
    print('witness',got.size,'exact',torch.cuda.get_device_name(0),torch.__version__,np.__version__,flush=True)
def boot():
    global torch
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.set_num_threads(1);witness()
def init():
    z=np.random.default_rng(901).normal(size=(6,2800))
    z.flags.writeable=False
    a=Exact(z)
    ans,_,_=solve({0:a},a,[(0,0,0)])
    assert len(ans)==4
    shortest(np.ones(32),2401)
