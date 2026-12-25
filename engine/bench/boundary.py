"""Stress probes at K=2001 and every measured width. Each diagonal window is a permutation of the same binary64 samples."""
import sys,math,json,csv,tempfile,subprocess,ctypes as ct
import numpy as np
from fractions import Fraction
from pathlib import Path
from driver import Driver,transform,scan
from compile_gpu import nvrtc,here
def exact(x,y,tau):
    w=len(x)
    def dyad(x):
        pairs=[float(a).as_integer_ratio() for a in x];d=max(q for p,q in pairs)
        return [p*(d//q) for p,q in pairs],d
    x,a=dyad(x);y,b=dyad(y)
    e=w*sum(z*z for z in x)-sum(x)**2
    f=w*sum(z*z for z in y)-sum(y)**2
    c=w*sum(m*n for m,n in zip(x,y))-sum(x)*sum(y)
    ok=e*10**12>w*a*a and f*10**12>w*b*b and c>0
    score=Fraction(c*c,e*f) if ok else None
    equal=bool(ok and 10000*c*c==tau*tau*e*f)
    return bool(ok and 10000*c*c>=tau*tau*e*f),equal,score
def stimuli(w,t):
    v={90:[1,3,3,1],95:[1,6,1,1,1],99:[1,13,5,2,1]}[t]
    x=np.zeros(w);x[:2*len(v):2]=v;x[1:2*len(v):2]=-np.asarray(v)
    y=x.copy();y[:2]*=-1
    assert exact(x,y,t)[1]
    rng=np.random.default_rng(w*100+t)
    for offset in (0,2**25,2**39):
        for exponent in (-23,-8,0,12,24):
            scale=math.ldexp(1.0,exponent)
            for j in range(3):
                frame=rng.permutation(w)
                a=offset+scale*x;b=offset+scale*y
                for d in (-1,0,1):
                    c=b.copy()
                    if d:c[0]=np.nextafter(b[0],np.inf if d>0 else -np.inf)
                    yield f'dc{offset}_p{exponent}_perm{j}_{d}',a[frame],c[frame]
    z=np.resize(np.array([1.,-1.]),w)
    q=math.sqrt(1e-12/w)
    for i in range(-8,9):
        val=q
        for j in range(abs(i)):val=np.nextafter(val,np.inf if i>0 else 0.)
        a=z*val
        yield f'energy_{i}',a,a.copy()
    yield 'anticorrelation',z,-z
    yield 'constant',z,z*0
    yield 'subnormal',z*np.nextafter(0.,1.),z*np.nextafter(0.,1.)
    yield 'mixed_scales',z*2.**-17,z*2.**38
    yield 'high_dc',2.**39+z*0.0001220703125,2.**39+z*0.0001220703125


def compile_test(g,w):
 if sys.platform=='win32':return nvrtc(False,w)
 def attr(k):
  v=ct.c_int();g.call('cuDeviceGetAttribute',ct.byref(v),k,0);return v.value
 with tempfile.TemporaryDirectory() as path:
  f=Path(path)/'probe.cubin'
  subprocess.run(['nvcc','-std=c++17','-O3','-arch=sm_'+str(attr(75))+str(attr(76)),'-DW='+str(w),'--ftz=false','--prec-div=true','--prec-sqrt=true','-cubin',str(here/'probe.cu'),'-o',str(f)],check=True)
  return f.read_bytes()
def run(folder):
 p=Path(folder);p.mkdir(exist_ok=True,parents=True);g=Driver();rows=[];K=2001
 for w in (128,256,400,800):
  g.load(compile_test(g,w),['stats','Grid','Strip'])
  for tau in (90,95,99):
   tests=list(stimuli(w,tau));n=len(tests);N=w+K-1
   # Identical test on two disjoint matching edges. A true edge must survive on both.
   X,Y=(np.repeat(np.array([np.resize(k[j],N) for k in tests])[:,None,:],2,axis=1) for j in (1,2))
   xx=transform(g,X,w);yy=transform(g,Y,w);cap=n*n*2;out=g.alloc(cap*16);cnt=g.alloc(8)
   results=[]
   for m,k in [('Grid',0),('Strip',7),('Strip',31)]:
    z=scan(g,m,w,K,tau,xx,yy,n,n,N,N,cnt,out,cap,k)
    assert np.all(z[:,2:]==K-1)
    results.append(np.bincount(z[z[:,0]==z[:,1],0],minlength=n))
   for i,(name,a,b) in enumerate(tests):
    good,tie,_=exact(a,b,tau)
    rows.append([w,tau,name,int(good),int(tie),*[int(v[i]) for v in results]])
   g.free()
 with (p/'gpu-boundary.csv').open('w',newline='') as f:
  c=csv.writer(f);c.writerow(['W','tau','case','oracle','tie','Grid','Strip7','Strip31']);c.writerows(rows)
 summary=dict(gpu=g.name,K=K,tests=len(rows),true=sum(k[3] for k in rows),ties=sum(k[4] for k in rows),false_negative_pairs=sum(int(min(k[5:])<2 and k[3]) for k in rows),negative_survivors=[sum(int(k[j]>0 and not k[3]) for k in rows) for j in (5,6,7)])
 (p/'gpu-boundary.json').write_text(json.dumps(summary))
 print(summary);assert summary['false_negative_pairs']==0
if __name__=='__main__':run(sys.argv[1])
