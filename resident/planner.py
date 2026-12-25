import gpu
import numpy as np
from numba import njit
@njit(cache=True)
def policy(sel,meta,rate):
    for j in range(len(sel)):
        y,g=sel[j];f,t,n=meta[y]
        # min marginal upper bound on the cost of testing the union
        first=0;second=0;best=1.e99
        limit=min(12,(2001-g)//160)
        if limit:
            for i in range(1,limit+1):
                p=rate[y+2*i] if t+160*i<n else -1.
                if p<best:best=p;first=i
        else:
            a=1.e99;b=0
            for i in range(11,0,-1):
                k=12-i
                p=rate[y+2*i] if t+160*i<n else 0.
                q=rate[y-2*k] if t>=160*k else 0.
                if q<a:a=q;b=k
                if a+p<best:best=a+p;first=i;second=b
        sel[j,1]=g+(first<<16)+(second<<20)
    return sel
@njit(cache=True)
def bestnext(j,s,k,ex,t,n,c):
    val=1.e99;pick=0
    for h in range(1,k+1):
        if h==ex:continue
        p=c[j+2*h*s] if 0<=t+s*h*160<n else -1.
        if p<val:val=p;pick=h
    return pick
@njit(cache=True)
def branch(sel,meta,cost):
    for i in range(len(sel)):
        j,p=sel[i];g=p&2047
        a=(p>>16)&15;b=(p>>20)&15
        _,t,n=meta[j]
        # A failed -b makes every +h with h<=12-b mandatory.
        # A failed +a makes every -h with h<=12-a mandatory.
        r=bestnext(j,1,(12-b if b else (2001-g)//160),a,t,n,cost)
        l=bestnext(j,-1,12-a,b,t,n,cost) if b else 0
        sel[i,1]=p|(r<<11)|(l<<24)
    return sel
def choose7(src,qry,e,method,x,y):
    assert method in ("branch","few")
    a=x['h'+e];b=y['h'+e];l=y['l'+e]
    sample=a[::max(1,len(a)//128)][:128].contiguous()
    delta=(gpu.torch.mm(b,sample.T,out_dtype=gpu.torch.float32)-l[:,None])/4194304
    cost=1+1200*(delta.clamp(-.025,.025)+.025).mean(1,dtype=gpu.torch.float64).cpu().numpy()
    out=[]
    for h,z,n in qry['spans']:
        w=cost[h:z]
        if method=='few':w=w+64*(len(w)+1)
        if method=='uniform':w=np.ones_like(w)
        ids,gaps=gpu.shortest(w,n)
        out.append(np.column_stack([ids+h,gaps]))
    sel=policy(np.concatenate(out).astype('i4'),qry['meta'],cost)
    return branch(sel,qry['meta'],cost)
def risk7(src,qry,e,method,x,y):
    if method in ('branch','few'):return choose7(src,qry,e,method,x,y)
    torch=gpu.torch
    a=x['h'+e];b=y['h'+e];l=y['l'+e]
    k,c,p=method.split('_')
    N=int(c);w=float(p)
    assert method=='prob_512_500'
    sample=a[::max(1,len(a)//N)][:N].contiguous()
    rates=[]
    for j in range(0,len(b),16384):
        z=torch.mm(b[j:j+16384],sample.T,out_dtype=torch.float32)
        d=(z-l[j:j+16384,None])/4194304
        rate=(d.clamp(-.025,.025)+.025).mean(1,dtype=torch.float64)
        rates.append(rate)
    cost=1.+w*torch.cat(rates).cpu().numpy()
    out=[]
    for h,z,n in qry['spans']:
        ids,gaps=gpu.shortest(cost[h:z],n)
        out.append(np.column_stack([ids+h,gaps]))
    return branch(policy(np.concatenate(out).astype('i4'),qry['meta'],cost),qry['meta'],cost)
gpu.plan=risk7
