import ctypes as ct,sys,os,numpy as np
win=sys.platform=='win32'
I=ct.c_int;P=ct.c_void_p
class Driver:
    def __init__(self):
        self.lib=ct.WinDLL('nvcuda.dll') if win else ct.CDLL('libcuda.so.1')
        self.call('cuInit',0)
        name=ct.create_string_buffer(100);self.call('cuDeviceGetName',name,100,0)
        self.name=name.value.decode()
        context=P();self.call('cuDevicePrimaryCtxRetain',ct.byref(context),0)
        self.call('cuCtxSetCurrent',context)
        self.func={};self.ptrs=[];self.modules=[]
    def load(self,blob,keys):
        mod=P();self.call('cuModuleLoadData',ct.byref(mod),blob)
        self.modules.append(mod)
        for k in keys:
            f=P();self.call('cuModuleGetFunction',ct.byref(f),mod,k.encode());self.func[k]=f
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
def recenter(V,shift):
 a=np.array(V[:,:2],order='C',copy=True).reshape(-1,V.shape[-1])
 if not shift:return a,0
 # Exact constant shift by Sterbenz. Exclude subnormal endpoint tests.
 lo=a.min(1);hi=a.max(1)
 mask=((lo>=1e-290)&(hi*.5<=lo))|((hi<=-1e-290)&(lo*.5>=hi))
 c=np.where(mask,a[:,0],0.)
 a-=c[:,None]
 return a,int(mask.sum())
def transform(g,V,w):
 a,shift=recenter(V,True)
 raw=g.push(a);small=g.alloc(a.size*4);m=g.alloc(a.size*16)
 g.run('stats',(a.shape[1]+127)//128,len(a),128,raw,m,a.shape[1],small)
 return small,m
def scan(g,mode,w,k,t,xx,yy,nx,ny,N,M,cnt,out,cap,tests=7):
 g.call('cuMemsetD8_v2',cnt,0,ct.c_size_t(8))
 size=N-w+1
 g.run(mode,(size+127)//128,nx*min(ny,65535//nx),128,xx[0],yy[0],xx[1],yy[1],nx,ny,N,M,k,t,tests,cap,cnt,out,gridz=(ny+65535//nx-1)//(65535//nx))
 j=int(g.pull(cnt,1,'i8')[0])
 if j>cap:raise OverflowError(j)
 return g.pull(out,(j,4))
