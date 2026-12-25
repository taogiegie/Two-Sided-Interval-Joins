"""Local Windows NVRTC alternative for environments without CuPy."""
from pathlib import Path
from gpu import CODE, THREADS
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
    def alloc(self,n,dtype="u1"):
        n*=np.dtype(dtype).itemsize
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

class Windows(Driver):
    def __init__(self):
        super().__init__()
        p=Path(os.environ["NVRTC_DLL"]).resolve()
        os.environ["PATH"]=str(p.parent)+os.pathsep+os.environ["PATH"]
        dllpath=os.add_dll_directory(str(p.parent))
        lib=ct.WinDLL(str(p))
        maj=I();mi=I();dr=I()
        lib.nvrtcVersion(ct.byref(maj),ct.byref(mi))
        self.call('cuDriverGetVersion',ct.byref(dr))
        self.info=dict(device=self.name,backend='windows-driver',nvrtc=f'{maj.value}.{mi.value}',cuda_driver=dr.value)
        pr=P()
        rc=lib.nvrtcCreateProgram(ct.byref(pr),CODE.encode(),b'filter.cu',0,None,None)
        if rc:raise RuntimeError('nvrtcCreateProgram',rc)
        def prop(which):
            v=I()
            self.call('cuDeviceGetAttribute',ct.byref(v),which,0)
            return str(v.value)
        opts=[('-arch=sm_'+prop(75)+prop(76)).encode(),b'--std=c++17']
        rc=lib.nvrtcCompileProgram(pr,len(opts),(ct.c_char_p*len(opts))(*opts))
        n=ct.c_size_t()
        lib.nvrtcGetProgramLogSize(pr,ct.byref(n))
        buf=ct.create_string_buffer(n.value)
        lib.nvrtcGetProgramLog(pr,buf)
        if buf.value:print(buf.value.decode())
        if rc:raise RuntimeError('nvrtcCompileProgram',rc)
        if lib.nvrtcGetCUBINSize(pr,ct.byref(n)):raise RuntimeError('nvrtcGetCUBINSize')
        buf=ct.create_string_buffer(n.value)
        if lib.nvrtcGetCUBIN(pr,buf):raise RuntimeError('nvrtcGetCUBIN')
        lib.nvrtcDestroyProgram(ct.byref(pr))
        self.load(buf.raw,['mark','triangles'])
    def clear(self,a,n):
        self.call('cuMemsetD8_v2',a,0,ct.c_size_t(n))
    def invoke(self,name,blocks,args):
        self.run(name,blocks[0],blocks[1] if len(blocks)>1 else 1,THREADS,*args)
    def sync(self):self.call('cuCtxSynchronize')
