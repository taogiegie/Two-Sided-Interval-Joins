from pathlib import Path
import ctypes as ct,os,sys,subprocess
from driver import Driver
here=Path(__file__).resolve().parent
def nvrtc(together=False,width=400):
 p=Path(os.environ['NVRTC_DLL']).resolve()
 dllpath=os.add_dll_directory(str(p.parent))
 lib=ct.WinDLL(str(p))
 pr=ct.c_void_p()
 s=(here/('combined.cu' if together else 'probe.cu')).read_text().replace('#include <cuda_runtime.h>','').encode()
 assert lib.nvrtcCreateProgram(ct.byref(pr),s,b'probe.cu',0,None,None)==0
 opts=[('-DW='+str(width)).encode(),b'-arch=sm_120',b'--std=c++17',b'--ftz=false',b'--prec-div=true',b'--prec-sqrt=true']
 rc=lib.nvrtcCompileProgram(pr,len(opts),(ct.c_char_p*len(opts))(*opts))
 n=ct.c_size_t()
 lib.nvrtcGetProgramLogSize(pr,ct.byref(n))
 buf=ct.create_string_buffer(n.value)
 lib.nvrtcGetProgramLog(pr,buf)
 if buf.value: print(buf.value.decode())
 assert not rc,rc
 assert not lib.nvrtcGetCUBINSize(pr,ct.byref(n))
 buf=ct.create_string_buffer(n.value)
 assert not lib.nvrtcGetCUBIN(pr,buf)
 lib.nvrtcDestroyProgram(ct.byref(pr))
 return buf.raw
def compile_kernels(g,withpacket):
 if sys.platform=='win32':
  code=nvrtc(withpacket)
  if withpacket:raise RuntimeError("Use the Linux nvcc build for Packet. No prebuilt binary is bundled.")
 else:
  def prop(which):
   v=ct.c_int()
   g.call('cuDeviceGetAttribute',ct.byref(v),which,0)
   return v.value
  arch='sm_'+str(prop(75))+str(prop(76))
  def build(name):
   path=here/(name+arch+'.cubin')
   subprocess.run(['nvcc','-O3','-std=c++17','-arch='+arch,'--ftz=false','--prec-div=true','--prec-sqrt=true','-cubin',str(here/(name+'.cu')),'-o',str(path)]+(['-DW=400'] if name in ('combined','probe') else []),check=True)
   return path.read_bytes()
  code=build('combined' if withpacket else 'probe')
  if withpacket:pcode=build('common7')
 g.load(code,'stats Grid Strip Fine Cluster Left Right Linear'.split()+(['sieve'] if withpacket else []))
 if withpacket:g.load(pcode,'pack80 gate refine'.split())
 import hashlib
 return [hashlib.sha256(z).hexdigest() for z in ([code,pcode] if withpacket else [code])]
if __name__=='__main__':
 g=Driver()
 print(g.name,compile_kernels(g,True))
 import packet
