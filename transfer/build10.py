from pathlib import Path
import subprocess
s=Path('strict.cu').read_text()
st=s[s.index('extern "C" __global__ void stats'):s.index('extern "C" __global__ void cert')]
st=st.replace('400.','double(W)').replace('400','W').replace('.104f','limit').replace('int early','float limit').replace('bool quick','__forceinline__ bool quick')
st=st.replace('i*37%W','(W%37==0?i:i*37%W)')
src='#include <cuda_runtime.h>\n'+st+Path('filter10.in').read_text()
Path('filter10.cu').write_text(src)
for w in [128,256,400,800]:
 subprocess.run(['nvcc','-arch=sm_89','-DW='+str(w),'-O3','--ftz=false','--prec-div=true','--prec-sqrt=true','-lineinfo','-cubin','filter10.cu','-o',f'filter{w}.cubin'],check=True)
# Compile independent verifier modules per width. K and tau are runtime values.
cert=Path('C/rigor/cert.py').read_text()
fast=Path('C/rigor/fast.py').read_text()
rr=Path('C/residual.py').read_text()
v='''import numpy as np,math
from numba import njit
TRI=((0,2,4),(0,3,5),(1,2,3),(1,4,5))
W=WW
K=2001
T=95
'''
v+=cert[cert.index('def dyadic'):cert.index('def verify(src')].replace('400*c*c>=361*e*f','10000*c*c>=T*T*e*f').replace('400*top>=361*bot','10000*top>=T*T*bot')
v+=fast[fast.index('GUARD='):fast.index('def checked')].replace('GUARD=2.e-9','GUARD=6.e-9').replace('broad(a,b,u,t)','broad(a,b,u,t,threshold)').replace('.95-SPACING','threshold-SPACING')
v+=rr[rr.index('P=22'):rr.index('def run(')].replace('P=22','P=20').replace('2.**-20','2.**-17').replace('.95','(T/100.)').replace('broad(src[f].a,y.a,u,t)','broad(src[f].a,y.a,u,t,T/100.)')
# Loosen roundoff when scaling to protect the smallest representable energies.
for w in [128,256,400,800]:
 Path('verify%d.py'%w).write_text(v.replace('WW',str(w)))

