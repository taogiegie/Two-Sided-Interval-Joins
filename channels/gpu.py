"""CUDA/NVRTC frontend. Default CuPy, optional Windows driver for local tests."""
from pathlib import Path
import numpy as np
from exact import checkpoints,layout

CODE=Path(__file__).with_name("filter.cu").read_text(encoding="ascii")
THREADS=128

class Cupy:
    def __init__(self):
        import cupy as cp
        self.cp=cp
        self.kernels={k:cp.RawKernel(CODE,k,options=('--std=c++17',),backend='nvrtc')
                      for k in ('mark','triangles')}
        r=cp.cuda.runtime
        dev=r.getDeviceProperties(cp.cuda.Device().id)
        self.info=dict(device=dev['name'].decode(),backend='cupy',cupy=cp.__version__,
                       cuda_runtime=r.runtimeGetVersion(),cuda_driver=r.driverGetVersion())
    def push(self,a):return self.cp.asarray(a)
    def alloc(self,n,dtype):return self.cp.empty(n,dtype=dtype)
    def clear(self,a,n):a.fill(0)
    def invoke(self,name,blocks,args):
        self.kernels[name](blocks,(THREADS,),tuple(np.int32(x) if isinstance(x,int) else x for x in args))
    def pull(self,a,n):return self.cp.asnumpy(a)
    def sync(self):self.cp.cuda.get_current_stream().synchronize()
    def free(self):pass

def positions(n,k):
    return np.ascontiguousarray([(u,t) for t,lo,hi in checkpoints(n,k) for u in range(lo,hi)],dtype=np.int32)

class Filter:
    def __init__(self,g,X,Q,k):
        self.g=g
        C,N=X.shape
        assert X.shape==Q.shape and C in (4,8,16,32,64) and 1<=k<=N-399
        assert X.dtype==Q.dtype==np.int64
        assert max(int(np.abs(a).max()) for a in (X,Q))<=32767
        self.C=C;self.N=N;self.ext=N-399-k
        self.X=g.push(X.astype(np.int16));self.Q=g.push(Q.astype(np.int16))
        pos=positions(N-399,k)
        self.pos=g.push(pos)
        self.slots=len(pos)
        self.edges=[(g.push(a.astype(np.int32)),len(a)) for a in layout(C)]
        self.rows=self.slots*C
        self.adj=g.alloc(self.rows,'u8')
        self.seen=g.alloc(self.rows,'u8')
        self.size=2*self.ext+4
        self.out=g.alloc(self.size,'i4')
        self.blocks=(self.slots+THREADS-1)//THREADS
        g.sync()
    def run(self,seeded):
        g=self.g
        edges,ne=self.edges[seeded]
        g.clear(self.adj,self.rows*8)
        g.clear(self.out,self.size*4)
        g.invoke('mark',(self.blocks,ne),(self.X,self.Q,edges,self.pos,self.N,self.C,self.slots,self.adj))
        g.invoke('triangles',(self.blocks,),(self.X,self.Q,self.pos,self.N,self.C,self.slots,
                                             self.ext,int(seeded),self.adj,self.seen,self.out))
        return g.pull(self.out,self.size)
    def decode(self,raw):
        assert np.all((raw[3:]==0)|(raw[3:]==1))
        return np.flatnonzero(raw[3:]).astype(np.int64)-self.ext
