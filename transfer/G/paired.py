"""Packet layouts and driver for the transfer benchmarks."""
from pathlib import Path
import sys,os,ctypes as ct,json,time,hashlib,csv,platform
for k in 'OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS'.split():os.environ[k]='1'
import numpy as np
here=Path(__file__).resolve().parent
os.chdir(here); win=sys.platform=='win32'
base=Path('../C/scale' if win else '../src')
sys.path.insert(0,str((here/'../C').resolve()))
from residual import solve,Exact
from merge import proxy,bound,shortest,M
from numba import njit
from fractions import Fraction
def layout(v,q,e):
    codes=[];stats=[];samples=[];limits=[];meta=[];spans=[];h=0
    for i,b in enumerate(v):
        n=b.shape[1]-399
        w,c,z,s,l=proxy(b[e],n,80 if q else 160,0,q)
        a,bad=bound(c,z,not q);a=np.pad(a,((0,0),(0,6))).astype('i2')
        assert a.min()>=0 and a.max()<=2048
        codes.append(a);stats.append(s if q else s[:,0])
        samples.append(np.pad(w,((0,0),(0,1))) if q else w[:,:400])
        if q:
            l=np.ceil(l/(M*M)).astype('i4');l[bad]=0;limits.append(l)
        k=len(a)
        meta.append(np.column_stack([np.full(k,i),np.arange(k)*(80 if q else 160),np.full(k,n)]).astype('i4'))
        spans.append((h,h+k,n));h+=k
    result={key:np.ascontiguousarray(np.concatenate(arr)) for key,arr in zip('cswm',[codes,stats,samples,meta])}
    if q:result['l']=np.concatenate(limits)
    return result,spans
def plan(x,y,spans,mode):
    sample=x['c'][::max(1,len(x['c'])//128)][:128].astype('f4')
    d=(y['c'].astype('f4')@sample.T-y['l'].astype('f4')[:,None])/np.float32(4194304)
    rate=1+1200*(np.clip(d,-.025,.025)+np.float32(.025)).mean(1,dtype='f8')
    z=[]
    for h,t,n in spans:
        w=rate[h:t]
        if mode=='few':w=w+64*(len(w)+1)
        ii,g=shortest(w,n)
        z.append(np.column_stack([ii+h,g]))
    return branch(policy(np.concatenate(z).astype('i4'),y['m'],rate),y['m'],rate)
@njit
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

@njit
def bestnext(j,s,k,ex,t,n,c):
    val=1.e99;pick=0
    for h in range(1,k+1):
        if h==ex:continue
        p=c[j+2*h*s] if 0<=t+s*h*160<n else -1.
        if p<val:val=p;pick=h
    return pick
@njit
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

I=ct.c_int;P=ct.c_void_p
class Driver:
    def __init__(self):
        self.lib=ct.WinDLL('nvcuda.dll') if win else ct.CDLL('libcuda.so.1')
        self.call('cuInit',0)
        name=ct.create_string_buffer(100);self.call('cuDeviceGetName',name,100,0)
        self.name=name.value.decode()
        context=P();self.call('cuDevicePrimaryCtxRetain',ct.byref(context),0)
        self.call('cuCtxSetCurrent',context)
        mod=P();self.call('cuModuleLoadData',ct.byref(mod),Path('paired.cubin').read_bytes())
        self.func={}
        for k in ('pack80','gate','refine','slabs','stats','cert','auditpass'):
            f=P();self.call('cuModuleGetFunction',ct.byref(f),mod,k.encode());self.func[k]=f
        self.ptrs=[]
    def call(self,key,*args):
        code=getattr(self.lib,key)(*args)
        if code:raise RuntimeError(key,code)
    def alloc(self,n):
        p=P();self.call('cuMemAlloc_v2',ct.byref(p),ct.c_size_t(n));self.ptrs.append(p);return p
    def push(self,x):
        x=np.ascontiguousarray(x);p=self.alloc(x.nbytes)
        self.call('cuMemcpyHtoD_v2',p,P(x.ctypes.data),ct.c_size_t(x.nbytes));return p
    def pull(self,p,n,dtype='i4'):
        x=np.empty(n,dtype=dtype)
        if x.nbytes:self.call('cuMemcpyDtoH_v2',P(x.ctypes.data),p,ct.c_size_t(x.nbytes))
        return x
    def run(self,k,gx,gy,bx,*args,gridz=1):
        vals=[x if isinstance(x,P) else I(int(x)) for x in args]
        params=(P*len(vals))(*(ct.addressof(v) for v in vals))
        self.call('cuLaunchKernel',self.func[k],gx,gy,gridz,bx,1,1,0,P(),params,P())
    def free(self):
        while self.ptrs:self.call('cuMemFree_v2',self.ptrs.pop())
