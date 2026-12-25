"""FAISS native dense range search on a PAA contraction plus residual norm."""
import os,sys,math,time,hashlib,json,platform,gc
from pathlib import Path
os.environ['NUMBA_CACHE_DIR']=str(Path('numba_cache').resolve())
import numpy as np
from numba import njit

import faiss,threadpoolctl
faiss.omp_set_num_threads(1)
assert faiss.__version__=='1.12.0'
W=400
K=2001
B=16
D=W//B+1
@njit
def paa(a,start,step,dst):
    n=len(a)
    s=np.zeros(n+1)
    e=np.zeros(n+1)
    for i in range(n):
        s[i+1]=s[i]+a[i]
        e[i+1]=e[i]+a[i]*a[i]
    for k in range(len(dst)):
        i=start+k*step
        mass=s[i+W]-s[i]
        ss=e[i+W]-e[i]-mass*mass/W
        assert ss>1e-12
        div=1./math.sqrt(B*ss)
        energy=0.
        for j in range(D-1):
            l=i+j*B
            z=(s[l+B]-s[l]-mass*(B/W))*div
            dst[k,j]=z
            energy+=z*z
        assert energy<=1.000001
        dst[k,D-1]=math.sqrt(max(0.,1.-energy))
@njit
def refine(raw,a,b,s):
    passes=[]
    for k in range(len(raw)):
        u=raw[k]
        xy=xx=yy=x=y=0.
        for j in range(W):
            v=a[u+j]
            w=b[s+j]
            xy+=v*w
            xx+=v*v
            yy+=w*w
            x+=v
            y+=w
        cov=W*xy-x*y
        ex=W*xx-x*x
        ey=W*yy-y*y
        if ex>W*1e-12 and ey>W*1e-12 and cov>=0.9499999*math.sqrt(ex*ey):
            passes.append(u)
    return passes
def build(x,h):
    offsets=np.cumsum([0]+[z.shape[1]-W+1 for z in x],dtype='i8')
    dst=np.empty((offsets[-1],D),'f4')
    for i,a in enumerate(x):
        paa(a[h],0,1,dst[offsets[i]:offsets[i+1]])
    index=faiss.IndexFlatIP(D)
    index.add(dst)
    assert index.ntotal==len(dst)
    return index,offsets
def search(index,offsets,x,y,h):
    probes=[(i,t) for i,b in enumerate(y) for t in range(K-1,b.shape[1]-W+1,K)]
    q=np.empty((len(probes),D),'f4')
    j=0
    for b in y:
        stop=j+(b.shape[1]-W+1)//K
        paa(b[h],K-1,K,q[j:stop])
        j=stop
    assert j==len(probes)
    t0=time.perf_counter()
    lims,_,ids=index.range_search(q,.9499)
    scan=time.perf_counter()-t0
    t0=time.perf_counter()
    seeds=[]
    for j,(i,t) in enumerate(probes):
        where=np.sort(ids[lims[j]:lims[j+1]])
        if len(where)==0:continue
        files=np.searchsorted(offsets,where,side='right')-1
        cuts=np.flatnonzero(np.diff(files))+1
        for left,right in zip(np.r_[0,cuts],np.r_[cuts,len(files)]):
            f=int(files[left])
            assert f>=0
            for u in refine(where[left:right]-offsets[f],x[f][h],y[i][h],t):
                seeds.append(dict(edge=h,q=i,t=t,f=f,u=u))
    return seeds,dict(edge=h,positions=len(probes)*int(offsets[-1]),probes=len(probes),ntotal=int(offsets[-1]),coarse=len(ids),passing=len(seeds),native_scan_s=scan,refine_s=time.perf_counter()-t0)


@njit
def norm(a,start,step,dst):
    for j in range(len(dst)):
        v=a[start+j*step:start+j*step+400]
        z=v-v.mean()
        s=np.sqrt(z@z)
        assert s>1.e-6
        dst[j]=z/s
